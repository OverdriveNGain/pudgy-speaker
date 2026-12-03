"""PCM metering, WAV probing, segment framing, MicBuffer, and sample archiving."""
from __future__ import annotations

import array
import math
import sys
import threading
import time
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from pudgy.logging import VoiceLogger

if TYPE_CHECKING:
    from pudgy.backends import CaptureProcess


def pcm_peak_level(data: bytes) -> float:
    """Peak amplitude of a raw s16le mono PCM chunk, normalized to `0.0..1.0`."""
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(data[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    peak = max(max(samples), -min(samples))
    return peak / 32768.0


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
) -> tuple[float, float]:
    """Return `(speech_seconds, trailing_silence_seconds)` for a PCM blob."""
    speech = 0.0
    silence = 0.0
    bps = rate * 2
    for i in range(0, len(audio), chunk_bytes):
        chunk = audio[i : i + chunk_bytes]
        step = len(chunk) / bps
        if pcm_peak_level(chunk) > silence_rms:
            speech += step
            silence = 0.0
        else:
            silence += step
    return speech, silence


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
    ) -> None:
        self._bps = rate * 2
        self._silence_rms = silence_rms
        self._preroll_max = max(0, int(self._bps * preroll_seconds))
        self._seg_end_silence = seg_end_silence
        self._seg_max_bytes = int(self._bps * seg_max_seconds)
        self._preroll: list[tuple[int, bytes]] = []
        self._preroll_bytes = 0
        self._seg_start: int | None = None
        self._silence = 0.0
        self._last_voice_at = 0.0

    def reset(self) -> None:
        """Discard any in-progress segment and preroll history."""
        self._preroll.clear()
        self._preroll_bytes = 0
        self._seg_start = None
        self._silence = 0.0
        self._last_voice_at = 0.0

    def feed(self, off: int, data: bytes, level: float, now: float) -> CompletedSegment | None:
        """Consume one PCM chunk; return a CompletedSegment when trailing silence cuts it."""
        end = off + len(data)
        if self._seg_start is None:
            if self._preroll_max > 0:
                self._preroll.append((off, data))
                self._preroll_bytes += len(data)
                while self._preroll and self._preroll_bytes > self._preroll_max:
                    _, dropped = self._preroll.pop(0)
                    self._preroll_bytes -= len(dropped)
            if level > self._silence_rms:
                self._seg_start = self._preroll[0][0] if self._preroll else off
                self._preroll.clear()
                self._preroll_bytes = 0
                self._silence = 0.0
                self._last_voice_at = now
            return None

        seg_bytes = end - self._seg_start
        if level > self._silence_rms:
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
        on_level: Callable[[float], None] | None = None,
        logger: VoiceLogger | None = None,
    ) -> None:
        self.proc = proc
        self._chunk_bytes = chunk_bytes
        self.keep = int(rate * 2 * keep_seconds)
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
        """Append one audio frame to the rolling buffer and emit its peak level."""
        with self.cond:
            self.chunks.append((self.end, data))
            self.end += len(data)
            while self.chunks and self.end - self.chunks[0][0] > self.keep:
                self.chunks.popleft()
            self.cond.notify_all()
        if self._on_level is not None:
            self._on_level(pcm_peak_level(data))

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
