"""Thread-safe loop state shared between the voice loop and dev dashboard."""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pudgy.config import Phase

# Meter peak decay per audio chunk, so a loud syllable leaves a visible tail
# instead of a one-frame flicker.
LEVEL_DECAY: float = 0.90


@dataclass(frozen=True)
class LoopSnapshot:
    """Immutable point-in-time snapshot of the voice loop state."""

    started: float
    phase: Phase
    phase_at: float
    level: float
    peak: float
    transcript: str
    reply: str
    timings: dict[str, float]
    turn: int
    wakes: int
    stopping: bool
    backend: str
    device: str
    agent: str
    last_error: str
    now: float
    wake_detector: str = ""
    last_wake_score: float | None = None
    wake_words: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dict for diagnostic dumps."""
        return {
            "started": self.started,
            "phase": self.phase.value,
            "phase_at": self.phase_at,
            "level": self.level,
            "peak": self.peak,
            "transcript": self.transcript,
            "reply": self.reply,
            "timings": dict(self.timings),
            "turn": self.turn,
            "wakes": self.wakes,
            "stopping": self.stopping,
            "backend": self.backend,
            "device": self.device,
            "agent": self.agent,
            "last_error": self.last_error,
            "now": self.now,
            "wake_detector": self.wake_detector,
            "last_wake_score": self.last_wake_score,
            "wake_words": list(self.wake_words),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> LoopSnapshot:
        """Reconstruct a LoopSnapshot from a parsed `state.json` dict."""
        raw_phase = data.get("phase")
        phase = Phase.IDLE
        if isinstance(raw_phase, str):
            for member in Phase:
                if member.value == raw_phase:
                    phase = member
                    break

        raw_timings = data.get("timings")
        timings: dict[str, float] = {}
        if isinstance(raw_timings, Mapping):
            for k, v in raw_timings.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    timings[k] = float(v)

        raw_words = data.get("wake_words")
        words: list[str] = []
        if isinstance(raw_words, Sequence) and not isinstance(raw_words, (str, bytes)):
            for w in raw_words:
                if isinstance(w, str) and w:
                    words.append(w)

        raw_score = data.get("last_wake_score")
        score = (
            float(raw_score)
            if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool)
            else None
        )

        return cls(
            started=_json_float(data.get("started"), 0.0),
            phase=phase,
            phase_at=_json_float(data.get("phase_at"), 0.0),
            level=_json_float(data.get("level"), 0.0),
            peak=_json_float(data.get("peak"), 0.0),
            transcript=_json_str(data.get("transcript"), ""),
            reply=_json_str(data.get("reply"), ""),
            timings=timings,
            turn=_json_int(data.get("turn"), 0),
            wakes=_json_int(data.get("wakes"), 0),
            stopping=bool(data.get("stopping", False)),
            backend=_json_str(data.get("backend"), ""),
            device=_json_str(data.get("device"), ""),
            agent=_json_str(data.get("agent"), "agent:main:voice"),
            last_error=_json_str(data.get("last_error"), ""),
            now=_json_float(data.get("now"), 0.0),
            wake_detector=_json_str(data.get("wake_detector"), ""),
            last_wake_score=score,
            wake_words=tuple(words),
        )


def _json_float(val: object, default: float) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return default


def _json_int(val: object, default: int) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return default


def _json_str(val: object, default: str) -> str:
    return val if isinstance(val, str) else default


@dataclass(frozen=True)
class PublishedState:
    """Snapshot + daemon metadata read from `state/voice/state.json`."""

    snapshot: LoopSnapshot
    pid: int
    updated_at: float
    silence_rms: float = 0.012
    wake_model_name: str = "tiny.en"
    wake_threshold: float = 0.8
    vad_enabled: bool = True
    vad_threshold: float = 0.5


def read_published_state(path: Path) -> PublishedState | None:
    """Read and parse `state.json`, returning None if absent or invalid."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_snap = payload.get("snapshot")
    if not isinstance(raw_snap, Mapping):
        return None
    raw_meta = payload.get("meta")
    meta: Mapping[str, object] = raw_meta if isinstance(raw_meta, Mapping) else {}
    raw_vad = meta.get("vad_enabled")
    vad_enabled = raw_vad if isinstance(raw_vad, bool) else True
    return PublishedState(
        snapshot=LoopSnapshot.from_dict(raw_snap),
        pid=_json_int(payload.get("pid"), 0),
        updated_at=_json_float(payload.get("updated_at"), 0.0),
        silence_rms=max(1e-6, _json_float(meta.get("silence_rms"), 0.012)),
        wake_model_name=_json_str(meta.get("wake_model_name"), "tiny.en"),
        wake_threshold=_json_float(meta.get("wake_threshold"), 0.8),
        vad_enabled=vad_enabled,
        vad_threshold=_json_float(meta.get("vad_threshold"), 0.5),
    )


class StatePublisher:
    """Periodically atomically writes `LoopState` snapshots to `state.json` for `observe`."""

    def __init__(
        self,
        state: LoopState,
        path: Path,
        *,
        meta: Mapping[str, object] | None = None,
        interval: float = 0.1,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._state = state
        self._path = path
        self._meta = dict(meta or {})
        self._interval = max(0.02, float(interval))
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def write_once(self) -> None:
        """Write current snapshot atomically; OS errors are suppressed cleanly."""
        snap = self._state.snapshot()
        payload = {
            "pid": os.getpid(),
            "updated_at": self._clock(),
            "meta": self._meta,
            "snapshot": snap.to_dict(),
        }
        tmp = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, default=str), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.write_once()

    def start(self) -> StatePublisher:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self.write_once()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="pudgy-state-publisher",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        th = self._thread
        if th is not None and th is not threading.current_thread():
            th.join(timeout=1.0)
        self._thread = None
        self.write_once()


class LoopState:
    """What the loop is doing right now; safe to read from another thread."""

    def __init__(
        self,
        *,
        agent: str = "agent:main:voice",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        now = self._clock()
        self.started: float = now
        self.phase: Phase = Phase.IDLE
        self.phase_at: float = now
        self.level: float = 0.0
        self.peak: float = 0.0
        self.transcript: str = ""
        self.reply: str = ""
        self.timings: dict[str, float] = {}
        self.turn: int = 0
        self.wakes: int = 0
        self.stopping: bool = False
        self.backend: str = ""
        self.device: str = ""
        self.agent: str = agent
        self.last_error: str = ""
        self.wake_detector: str = ""
        self.last_wake_score: float | None = None
        self.wake_words: tuple[str, ...] = ()

    def set_phase(self, phase: Phase) -> None:
        with self._lock:
            if phase != self.phase:
                self.phase = phase
                self.phase_at = self._clock()

    def observe_level(self, level: float) -> None:
        """One mic chunk goes by: update the meter and decay the peak hold."""
        with self._lock:
            self.level = level
            self.peak = max(level, self.peak * LEVEL_DECAY)

    def reset_meter(self) -> None:
        with self._lock:
            self.level = 0.0
            self.peak = 0.0

    def set_transcript(self, text: str) -> None:
        with self._lock:
            self.transcript = text or ""

    def set_reply(self, text: str, timings: Mapping[str, float] | None = None) -> None:
        with self._lock:
            self.reply = text or ""
            if timings is not None:
                self.timings = dict(timings)
            self.turn += 1

    def set_timings(self, timings: Mapping[str, float] | None) -> None:
        with self._lock:
            self.timings = dict(timings or {})

    def count_wake(self) -> None:
        with self._lock:
            self.wakes += 1

    def set_backend(self, label: str, device: str = "") -> None:
        with self._lock:
            self.backend = label
            if device:
                self.device = device

    def set_stopping(self, stopping: bool) -> None:
        with self._lock:
            self.stopping = bool(stopping)

    def set_error(self, text: str) -> None:
        with self._lock:
            self.last_error = text or ""

    def set_wake_detector(self, label: str) -> None:
        with self._lock:
            self.wake_detector = label

    def set_wake_score(self, score: float | None) -> None:
        with self._lock:
            self.last_wake_score = score

    def set_wake_words(self, words: Sequence[str]) -> None:
        with self._lock:
            self.wake_words = tuple(words)

    def snapshot(self) -> LoopSnapshot:
        """Return a copied snapshot so callers never hold the lock or mutate state."""
        with self._lock:
            return LoopSnapshot(
                started=self.started,
                phase=self.phase,
                phase_at=self.phase_at,
                level=self.level,
                peak=self.peak,
                transcript=self.transcript,
                reply=self.reply,
                timings=dict(self.timings),
                turn=self.turn,
                wakes=self.wakes,
                stopping=self.stopping,
                backend=self.backend,
                device=self.device,
                agent=self.agent,
                last_error=self.last_error,
                now=self._clock(),
                wake_detector=self.wake_detector,
                last_wake_score=self.last_wake_score,
                wake_words=self.wake_words,
            )
