"""PCM metering, WAV probing, VAD/segment framing, MicBuffer, and sample archiving."""
from __future__ import annotations

import array
import importlib.util
import math
import sys
import threading
import time
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
import numpy.typing as npt

from pudgy.config import LevelMode
from pudgy.logging import VoiceLogger

if TYPE_CHECKING:
    from pudgy.backends import CaptureProcess


def _decode_s16le(data: bytes) -> array.array[int] | None:
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return None
    samples = array.array("h")
    samples.frombytes(data[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def pcm_peak_level(data: bytes) -> float:
    """Peak amplitude of a raw s16le mono PCM chunk, normalized to `0.0..1.0`."""
    samples = _decode_s16le(data)
    if samples is None:
        return 0.0
    peak = max(max(samples), -min(samples))
    return peak / 32768.0


def pcm_rms_level(data: bytes) -> float:
    """True RMS amplitude of a raw s16le mono PCM chunk, normalized to `0.0..1.0`."""
    samples = _decode_s16le(data)
    if samples is None:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq) / 32768.0


def pcm_level(data: bytes, *, mode: LevelMode = "peak") -> float:
    """Compute PCM chunk amplitude using the configured metering mode."""
    if mode == "rms":
        return pcm_rms_level(data)
    return pcm_peak_level(data)


def amplitude_to_dbfs(level: float, *, floor_db: float = -90.0) -> float:
    """Convert linear amplitude (`0.0..1.0`) to dBFS, clamped to `floor_db`."""
    if level <= 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(level))


def is_pcm_wav(
    path: Path | str,
    *,
    rate: int = 48000,
    channels: int = 2,
    sampwidth: int = 2,
) -> bool:
    """True when `path` is an existing readable PCM wav matching the given parameters."""
    p = Path(path)
    if not p.exists():
        return False
    try:
        with wave.open(str(p), "rb") as w:
            return bool(
                w.getframerate() == rate
                and w.getnchannels() == channels
                and w.getsampwidth() == sampwidth
            )
    except (OSError, wave.Error, EOFError):
        return False


def scan_levels(
    audio: bytes,
    *,
    chunk_bytes: int = 4000,
    rate: int = 16000,
    silence_rms: float = 0.012,
    mode: LevelMode = "peak",
    speech_detector: SpeechDetectorProto | None = None,
) -> tuple[float, float]:
    """Return `(speech_seconds, trailing_silence_seconds)` for a PCM blob."""
    speech = 0.0
    silence = 0.0
    bps = rate * 2
    for i in range(0, len(audio), chunk_bytes):
        chunk = audio[i : i + chunk_bytes]
        step = len(chunk) / bps
        lvl = pcm_level(chunk, mode=mode)
        voiced = speech_detector.is_speech(chunk, lvl) if speech_detector else (lvl > silence_rms)
        if voiced:
            speech += step
            silence = 0.0
        else:
            silence += step
    return speech, silence


def discover_bundled_silero_vad() -> Path | None:
    """Locate the Silero VAD ONNX model bundled inside `faster_whisper.assets`, if any."""
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None or not spec.origin:
        return None
    assets = Path(spec.origin).resolve().parent / "assets"
    if not assets.is_dir():
        return None
    for name in ("silero_vad_v6.onnx", "silero_vad.onnx"):
        candidate = assets / name
        if candidate.is_file():
            return candidate
    matches = sorted(assets.glob("silero_vad*.onnx"))
    return matches[0] if matches else None


def reset_speech_detector(detector: SpeechDetectorProto | None) -> None:
    """Reset recurrent state on a speech detector when supported."""
    if detector is None:
        return
    reset_fn = getattr(detector, "reset", None)
    if callable(reset_fn):
        reset_fn()


class SpeechDetectorProto(Protocol):
    """Frame-level speech classifier (energy gate or neural VAD)."""

    def is_speech(self, data: bytes, level: float) -> bool: ...


class EnergySpeechDetector:
    """Simple amplitude threshold detector (`level > silence_rms`)."""

    def __init__(self, silence_rms: float) -> None:
        self._silence_rms = silence_rms

    def is_speech(self, data: bytes, level: float) -> bool:
        return level > self._silence_rms


_SileroVariant = Literal["v6", "v5", "v4"]


def _default_silero_session(model_path: Path) -> object:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
        sess_options=opts,
    )


def _detect_silero_variant(session: object) -> _SileroVariant:
    get_inputs = getattr(session, "get_inputs", None)
    if callable(get_inputs):
        names = {str(getattr(inp, "name", "")) for inp in get_inputs()}
        if "state" in names:
            return "v5"
        if "h" in names and "c" in names and "sr" in names:
            return "v4"
    return "v6"


class SileroVadDetector:
    """Streaming Silero VAD ONNX detector gated by a room loudness floor."""

    def __init__(
        self,
        model_path: Path,
        *,
        threshold: float = 0.5,
        rate: int = 16000,
        fallback_rms: float = 0.012,
        logger: VoiceLogger | None = None,
        session_factory: Callable[[Path], object] | None = None,
    ) -> None:
        self._model_path = model_path
        self._threshold = threshold
        self._rate = rate
        self._frame_samples = 512 if rate >= 16000 else 256
        self._context_samples = 64 if rate >= 16000 else 32
        self._fallback = EnergySpeechDetector(fallback_rms)
        self._logger = logger
        self._session_factory = session_factory or _default_silero_session
        self._session: object | None = None
        self._variant: _SileroVariant | None = None
        self._unavailable = not model_path.is_file()
        self._warned = False
        self._carry: npt.NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._context: npt.NDArray[np.float32] = np.zeros(
            self._context_samples, dtype=np.float32
        )
        self._h: npt.NDArray[np.float32] | None = None
        self._c: npt.NDArray[np.float32] | None = None
        self._state: npt.NDArray[np.float32] | None = None

    def reset(self) -> None:
        """Clear streaming sample carry-over and recurrent LSTM states."""
        self._carry = np.zeros(0, dtype=np.float32)
        self._context = np.zeros(self._context_samples, dtype=np.float32)
        if self._h is not None:
            self._h.fill(0.0)
        if self._c is not None:
            self._c.fill(0.0)
        if self._state is not None:
            self._state.fill(0.0)

    def _ensure_session(self) -> object:
        if self._session is None:
            session = self._session_factory(self._model_path)
            variant = _detect_silero_variant(session)
            self._session = session
            self._variant = variant
            if variant == "v5":
                self._state = np.zeros((2, 1, 128), dtype=np.float32)
            elif variant == "v4":
                self._h = np.zeros((2, 1, 64), dtype=np.float32)
                self._c = np.zeros((2, 1, 64), dtype=np.float32)
            else:
                self._h = np.zeros((1, 1, 128), dtype=np.float32)
                self._c = np.zeros((1, 1, 128), dtype=np.float32)
        return self._session

    def _run_frame(
        self,
        session: object,
        frame: npt.NDArray[np.float32],
        *,
        commit_state: bool,
    ) -> float:
        run_fn = getattr(session, "run", None)
        if not callable(run_fn):
            raise RuntimeError("ONNX session missing run()")
        variant = self._variant or "v6"
        if variant == "v5":
            state = (
                self._state
                if self._state is not None
                else np.zeros((2, 1, 128), dtype=np.float32)
            )
            window = np.concatenate([self._context, frame])[None, :]
            sr_arr = np.array(self._rate, dtype=np.int64)
            out = run_fn(None, {"input": window, "state": state, "sr": sr_arr})
            if commit_state:
                self._state = np.asarray(out[1], dtype=np.float32)
                self._context = frame[-self._context_samples :].copy()
            return float(np.asarray(out[0]).ravel()[0])
        if variant == "v4":
            h = self._h if self._h is not None else np.zeros((2, 1, 64), dtype=np.float32)
            c = self._c if self._c is not None else np.zeros((2, 1, 64), dtype=np.float32)
            sr_arr = np.array(self._rate, dtype=np.int64)
            out = run_fn(None, {"input": frame[None, :], "sr": sr_arr, "h": h, "c": c})
            if commit_state:
                self._h = np.asarray(out[1], dtype=np.float32)
                self._c = np.asarray(out[2], dtype=np.float32)
            return float(np.asarray(out[0]).ravel()[0])

        h = self._h if self._h is not None else np.zeros((1, 1, 128), dtype=np.float32)
        c = self._c if self._c is not None else np.zeros((1, 1, 128), dtype=np.float32)
        window = np.concatenate([self._context, frame])[None, :]
        out = run_fn(None, {"input": window, "h": h, "c": c})
        if commit_state:
            self._h = np.asarray(out[1], dtype=np.float32)
            self._c = np.asarray(out[2], dtype=np.float32)
            self._context = frame[-self._context_samples :].copy()
        return float(np.asarray(out[0]).ravel()[0])

    def _warn_fallback(self, exc: Exception) -> None:
        if not self._warned:
            self._warned = True
            if self._logger is not None:
                self._logger.log(
                    f"vad: Silero VAD unavailable ({exc}), falling back to loudness gate"
                )

    def is_speech(self, data: bytes, level: float) -> bool:
        # Combined gate: audio must meet the room loudness floor before invoking VAD.
        if not self._fallback.is_speech(data, level):
            return False
        if self._unavailable:
            return True
        usable = len(data) - (len(data) % 2)
        if usable <= 0:
            return False
        try:
            session = self._ensure_session()
            pcm = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            self._carry = np.concatenate([self._carry, pcm]) if self._carry.size else pcm
            max_prob = 0.0
            frames_run = 0
            while len(self._carry) >= self._frame_samples:
                frame = self._carry[: self._frame_samples]
                self._carry = self._carry[self._frame_samples :]
                prob = self._run_frame(session, frame, commit_state=True)
                max_prob = max(max_prob, prob)
                frames_run += 1
            if frames_run == 0 and self._carry.size > 0:
                padded = np.pad(self._carry, (0, self._frame_samples - self._carry.size))
                max_prob = self._run_frame(session, padded, commit_state=False)
            return max_prob >= self._threshold
        except Exception as exc:
            self._unavailable = True
            self._warn_fallback(exc)
            return True


@dataclass(frozen=True)
class CompletedSegment:
    """Byte bounds and trailing close duration for a framed speech segment."""

    start: int
    end: int
    close_seconds: float


class SegmentDetector:
    """Frames speech segments from rolling PCM chunks using preroll and trailing silence."""

    def __init__(
        self,
        *,
        rate: int,
        silence_rms: float,
        preroll_seconds: float,
        seg_end_silence: float,
        seg_max_seconds: float,
        min_voice_chunks: int = 1,
        speech_detector: SpeechDetectorProto | None = None,
    ) -> None:
        self._bps = rate * 2
        self._preroll_max = max(0, int(self._bps * preroll_seconds))
        self._seg_end_silence = seg_end_silence
        self._seg_max_bytes = int(self._bps * seg_max_seconds)
        self._min_voice_chunks = max(1, min_voice_chunks)
        self._detector: SpeechDetectorProto = speech_detector or EnergySpeechDetector(silence_rms)
        self._preroll: list[tuple[int, bytes]] = []
        self._preroll_bytes = 0
        self._voice_streak = 0
        self._streak_start: int | None = None
        self._seg_start: int | None = None
        self._silence = 0.0
        self._last_voice_at = 0.0

    def reset(self) -> None:
        """Discard any in-progress segment, preroll history, and neural VAD state."""
        self._preroll.clear()
        self._preroll_bytes = 0
        self._voice_streak = 0
        self._streak_start = None
        self._seg_start = None
        self._silence = 0.0
        self._last_voice_at = 0.0
        reset_speech_detector(self._detector)

    def feed(self, off: int, data: bytes, level: float, now: float) -> CompletedSegment | None:
        """Consume one PCM chunk; return a CompletedSegment when trailing silence cuts it."""
        end = off + len(data)
        voiced = self._detector.is_speech(data, level)

        if self._seg_start is None:
            if self._preroll_max > 0:
                self._preroll.append((off, data))
                self._preroll_bytes += len(data)
                while self._preroll and self._preroll_bytes > self._preroll_max:
                    _, dropped = self._preroll.pop(0)
                    self._preroll_bytes -= len(dropped)
            if voiced:
                if self._voice_streak == 0:
                    self._streak_start = off
                self._voice_streak += 1
                if self._voice_streak >= self._min_voice_chunks:
                    onset = self._streak_start if self._streak_start is not None else off
                    self._seg_start = (
                        min(self._preroll[0][0], onset) if self._preroll else onset
                    )
                    self._preroll.clear()
                    self._preroll_bytes = 0
                    self._voice_streak = 0
                    self._streak_start = None
                    self._silence = 0.0
                    self._last_voice_at = now
            else:
                self._voice_streak = 0
                self._streak_start = None
            return None

        seg_bytes = end - self._seg_start
        if voiced:
            self._silence = 0.0
            self._last_voice_at = now
        else:
            self._silence += len(data) / self._bps

        too_long = seg_bytes >= self._seg_max_bytes
        if self._silence < self._seg_end_silence and not too_long:
            return None

        seg_start = self._seg_start
        close_s = now - self._last_voice_at if self._last_voice_at else 0.0
        self.reset()
        return CompletedSegment(start=seg_start, end=end, close_seconds=close_s)


class AudioSource(Protocol):
    """Addressable rolling audio stream consumed by capture/loop logic."""

    dead: bool

    def mark(self) -> int: ...

    def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]: ...

    def blob(self, start: int, end: int | None = None) -> bytes: ...

    def wait(self, cursor: int, timeout: float = 0.25) -> None: ...

    def stop(self) -> None: ...


class MicBuffer:
    """Continuous mic reader thread with a rolling absolute-offset buffer."""

    def __init__(
        self,
        proc: CaptureProcess,
        *,
        rate: int = 16000,
        chunk_bytes: int = 4000,
        keep_seconds: float = 45.0,
        level_mode: LevelMode = "peak",
        on_level: Callable[[float], None] | None = None,
        logger: VoiceLogger | None = None,
    ) -> None:
        self.proc = proc
        self._chunk_bytes = chunk_bytes
        self.keep = int(rate * 2 * keep_seconds)
        self._level_mode = level_mode
        self._on_level = on_level
        self._logger = logger
        self.chunks: deque[tuple[int, bytes]] = deque()
        self.end = 0  # absolute offset one past the newest byte
        self.cond = threading.Condition()
        self._stop_event = threading.Event()
        self.dead = False  # True once capture process exits (mic gone)
        self.thread = threading.Thread(target=self._run, daemon=True)

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def start(self) -> MicBuffer:
        self.thread.start()
        return self

    def _log(self, msg: str) -> None:
        if self._logger is not None:
            self._logger.log(msg)

    def _push(self, data: bytes) -> None:
        """Append one audio frame to the rolling buffer and emit its level."""
        with self.cond:
            self.chunks.append((self.end, data))
            self.end += len(data)
            while self.chunks and self.end - self.chunks[0][0] > self.keep:
                self.chunks.popleft()
            self.cond.notify_all()
        if self._on_level is not None:
            self._on_level(pcm_level(data, mode=self._level_mode))

    def _run(self) -> None:
        stdout = self.proc.stdout
        if stdout is None:
            self.dead = True
            with self.cond:
                self.cond.notify_all()
            self._log("mic: capture process has no stdout")
            return
        pending = bytearray()
        while not self._stop_event.is_set():
            data = stdout.read(self._chunk_bytes - len(pending))
            if self._stop_event.is_set():
                return
            if not data:
                if pending:
                    self._push(bytes(pending))
                    pending.clear()
                if self.proc.poll() is not None:
                    self.dead = True
                    with self.cond:
                        self.cond.notify_all()
                    self._log(f"mic: capture process exited (rc={self.proc.returncode})")
                    return
                time.sleep(0.05)
                continue
            pending.extend(data)
            while len(pending) >= self._chunk_bytes:
                chunk = bytes(pending[: self._chunk_bytes])
                del pending[: self._chunk_bytes]
                self._push(chunk)

    def mark(self) -> int:
        """Absolute offset of the newest buffered byte (a 'now' cursor)."""
        with self.cond:
            return self.end

    def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
        """Chunk pairs newer than cursor, trimmed so the first one starts at it."""
        with self.cond:
            out = [(o, d) for (o, d) in self.chunks if o + len(d) > cursor]
        if not out:
            return []
        first_off, first_data = out[0]
        skip = max(0, cursor - first_off)
        if skip:
            out[0] = (cursor, first_data[skip:])
        return out

    def blob(self, start: int, end: int | None = None) -> bytes:
        """Buffered audio between two absolute offsets (clipped to what is held)."""
        with self.cond:
            chunks = list(self.chunks)
        buf = bytearray()
        for off, data in chunks:
            if off + len(data) <= start:
                continue
            if end is not None and off >= end:
                break
            a = max(0, start - off)
            b = len(data) if end is None else min(len(data), end - off)
            if b > a:
                buf += data[a:b]
        return bytes(buf)

    def wait(self, cursor: int, timeout: float = 0.25) -> None:
        """Block briefly until audio newer than cursor arrives or buffer stops."""
        with self.cond:
            if not self._stop_event.is_set() and not self.dead and self.end <= cursor:
                self.cond.wait(timeout)

    def stop(self) -> None:
        with self.cond:
            self._stop_event.set()
            self.cond.notify_all()


def save_sample(
    raw: bytes,
    tag: str,
    *,
    state_dir: Path,
    rate: int = 16000,
    keep_last: int = 20,
    logger: VoiceLogger | None = None,
) -> Path | None:
    """Save accepted/rejected wake audio for later auditing, retaining the newest clips."""
    try:
        target_dir = state_dir / f"{tag}s"
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(raw)
        files = sorted((p for p in target_dir.iterdir() if p.is_file()), key=lambda p: p.name)
        to_remove = files if keep_last <= 0 else files[:-keep_last]
        for old in to_remove:
            old.unlink()
        return path if keep_last > 0 else None
    except (OSError, wave.Error) as exc:
        if logger is not None:
            logger.log(f"save_sample failed: {exc}")
        return None
