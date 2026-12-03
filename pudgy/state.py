"""Thread-safe loop state shared between the voice loop and dev dashboard."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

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
