"""Audio backends for the Pudgy voice loop (Linux ALSA / macOS AVFoundation)."""
from __future__ import annotations

import atexit
import contextlib
import fcntl
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from pudgy.audio import is_pcm_wav

RATE: int = 16000  # mic sample rate, both platforms
PLAYBACK_RATE: int = 48000  # stereo output sample rate
PLAYBACK_CHANNELS: int = 2
PLAYBACK_SAMPWIDTH: int = 2
PLAYBACK_CHUNK_FRAMES: int = 960  # 20 ms at 48 kHz
PLAYBACK_CHUNK_BYTES: int = PLAYBACK_CHUNK_FRAMES * PLAYBACK_CHANNELS * PLAYBACK_SAMPWIDTH
PLAYBACK_DRAIN_CHUNKS: int = 4  # 80 ms drain tail before returning from play()
_LINUX_F_SETPIPE_SZ: int = 1031
DEFAULT_CARD: str = "hw:1,0"  # EMEET OfficeCore M1A on amon-server
DEFAULT_DARWIN_DEVICE: str = ":default"  # macOS system default audio input
MAC_FFMPEG_HINT: str = "ffmpeg is required on macOS: brew install ffmpeg (then re-run)"
_ALSA_CARD_RE = re.compile(r"^card\s+(\d+):", re.I)


class BackendError(RuntimeError):
    """A backend is unusable on this machine; the message is user-facing."""


class ReadablePipe(Protocol):
    """Minimal byte-stream protocol matching subprocess stdout."""

    def read(self, n: int = -1, /) -> bytes: ...


class CaptureProcess(Protocol):
    """Subprocess-compatible capture handle."""

    @property
    def stdout(self) -> ReadablePipe | None: ...

    @property
    def returncode(self) -> int | None: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...


class PlaybackProcess(Protocol):
    """Subprocess-compatible playback handle supporting barge-in termination."""

    @property
    def returncode(self) -> int | None: ...

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...


def terminate_process(proc: object, *, timeout: float = 2.0) -> None:
    """Terminate a subprocess (and its POSIX process group when session-isolated)."""
    popen_cls = subprocess.Popen
    if isinstance(popen_cls, type) and isinstance(proc, popen_cls):
        pid = getattr(proc, "pid", None)
        if os.name == "posix" and isinstance(pid, int) and pid > 0:
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(OSError):
                    proc.terminate()
        else:
            with contextlib.suppress(OSError):
                proc.terminate()
        if timeout > 0:
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix" and isinstance(pid, int) and pid > 0:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        with contextlib.suppress(OSError):
                            proc.kill()
                else:
                    with contextlib.suppress(OSError):
                        proc.kill()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=0.5)
        return

    term = getattr(proc, "terminate", None)
    if callable(term):
        with contextlib.suppress(OSError):
            term()
    if timeout > 0:
        wait = getattr(proc, "wait", None)
        if callable(wait):
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                wait(timeout=timeout)


class AudioBackend(ABC):
    """The seam: everything the loop needs from an audio device."""

    name: str = "base"

    def check(self) -> None:
        """Raise BackendError when the required binaries are missing."""
        return None

    @abstractmethod
    def capture_proc(self) -> CaptureProcess:
        """Start a capture process streaming raw s16le mono 16 kHz PCM on stdout."""

    @abstractmethod
    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        """Play a wav/mp3 file and return the player exit code."""

    def play_proc(
        self,
        path: str,
        volume: float = 1.0,
        raw: bool = True,
    ) -> PlaybackProcess | None:
        """Start non-blocking playback when supported (None falls back to blocking `play`)."""
        return None

    def play_interruptible(
        self,
        path: str,
        *,
        volume: float = 1.0,
        raw: bool = True,
        should_stop: Callable[[], bool] | None = None,
        poll_interval: float = 0.05,
        timeout: float = 120.0,
    ) -> tuple[int, bool]:
        """Play audio, terminating early if `should_stop()` becomes True."""
        if should_stop is None:
            return self.play(path, volume, raw), False
        if should_stop():
            return -15, True
        proc = self.play_proc(path, volume, raw)
        if proc is None:
            return self.play(path, volume, raw), False
        deadline = time.monotonic() + timeout
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc, False
            if should_stop() or time.monotonic() > deadline:
                terminate_process(proc, timeout=2.0)
                return -15, True
            time.sleep(poll_interval)

    def list_devices(self) -> list[str]:
        return []

    def open_playback(self, *, dither_lsb: int = 1) -> bool:
        """Optionally start a persistent playback keepalive stream (no-op by default)."""
        return False

    def close_playback(self) -> None:
        """Stop the persistent playback keepalive stream if open (no-op by default)."""
        return None

    @property
    def device_name(self) -> str:
        """Short identifier of the active audio device, if applicable."""
        return ""

    def describe(self) -> str:
        """One-line device summary for logs and the dev dashboard footer."""
        return self.name


def _wav_is_48k_stereo(path: str) -> bool:
    """True for a wav aplay can take without conversion (the chime format)."""
    if not path.lower().endswith(".wav"):
        return False
    return is_pcm_wav(
        path,
        rate=PLAYBACK_RATE,
        channels=PLAYBACK_CHANNELS,
        sampwidth=PLAYBACK_SAMPWIDTH,
    )


def make_keepalive_pcm(
    frames: int,
    channels: int = PLAYBACK_CHANNELS,
    dither_lsb: int = 1,
) -> bytes:
    """Build low-level PCM (pure zeros or ±dither_lsb LSB white dither ≈ −90 dBFS)."""
    total = max(0, frames) * max(1, channels)
    if total == 0:
        return b""
    dither = max(0, min(64, int(dither_lsb)))
    if dither == 0:
        return b"\x00" * (total * PLAYBACK_SAMPWIDTH)
    rng = np.random.default_rng(0x50554447)
    samples = rng.integers(-dither, dither + 1, size=total, dtype=np.int16)
    return samples.tobytes()


def _decode_pcm_wav_in_memory(path: str, volume: float) -> bytes | None:
    """Decode and resample a 16-bit PCM WAV directly to 48 kHz stereo PCM via NumPy."""
    try:
        with wave.open(path, "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            comptype = wf.getcomptype()
            if (
                sampwidth != PLAYBACK_SAMPWIDTH
                or comptype != "NONE"
                or channels not in (1, 2)
                or rate <= 0
            ):
                return None
            raw = wf.readframes(wf.getnframes())
    except (OSError, wave.Error, EOFError):
        return None

    frame_bytes = channels * PLAYBACK_SAMPWIDTH
    aligned = len(raw) - (len(raw) % frame_bytes)
    raw = raw[:aligned]
    if not raw:
        return b""

    if rate == PLAYBACK_RATE and channels == PLAYBACK_CHANNELS:
        if volume == 1.0:
            return raw
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) * float(volume)
        return bytes(np.clip(np.rint(arr), -32768.0, 32767.0).astype(np.int16).tobytes())

    n_frames = len(raw) // frame_bytes
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(n_frames, channels)
    if rate != PLAYBACK_RATE:
        out_frames = max(1, int(round(n_frames * PLAYBACK_RATE / rate)))
        if n_frames == 1:
            resampled = np.repeat(samples, out_frames, axis=0)
        else:
            x_old = np.linspace(0.0, float(n_frames - 1), num=n_frames, dtype=np.float64)
            x_new = np.linspace(0.0, float(n_frames - 1), num=out_frames, dtype=np.float64)
            resampled = np.empty((out_frames, channels), dtype=np.float32)
            for ch in range(channels):
                resampled[:, ch] = np.interp(x_new, x_old, samples[:, ch]).astype(np.float32)
    else:
        resampled = samples

    if channels == 1:
        ch0 = resampled[:, 0]
        resampled = np.column_stack((ch0, ch0))

    if volume != 1.0:
        resampled = resampled * float(volume)
    return bytes(np.clip(np.rint(resampled), -32768.0, 32767.0).astype(np.int16).tobytes())


def decode_pcm_48k_stereo(path: str, volume: float = 1.0) -> bytes | None:
    """Decode `path` to 48 kHz stereo s16le PCM, handling 16-bit WAVs in memory."""
    in_mem = _decode_pcm_wav_in_memory(path, volume)
    if in_mem is not None:
        return in_mem
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                path,
                "-af",
                f"volume={volume}",
                "-f",
                "s16le",
                "-ar",
                str(PLAYBACK_RATE),
                "-ac",
                str(PLAYBACK_CHANNELS),
                "-",
            ],
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    raw_out = res.stdout
    aligned = len(raw_out) - (len(raw_out) % (PLAYBACK_CHANNELS * PLAYBACK_SAMPWIDTH))
    return raw_out[:aligned]


class _WritablePipe(Protocol):
    def write(self, data: bytes, /) -> object: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class _SinkProcess(Protocol):
    @property
    def stdin(self) -> _WritablePipe | None: ...

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...


@dataclass
class _ActiveClip:
    data: bytes
    pos: int = 0
    drain_remaining: int = PLAYBACK_DRAIN_CHUNKS
    rc: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)


def _shrink_pipe_bytes(pipe: object) -> bool:
    """Shrink Linux pipe capacity to <= 1–2 pages so ALSA paces writes with low latency."""
    if os.uname().sysname != "Linux":
        return False
    fileno_fn = getattr(pipe, "fileno", None)
    if not callable(fileno_fn):
        return False
    try:
        fd = fileno_fn()
        if not isinstance(fd, int):
            return False
        page = os.sysconf("SC_PAGESIZE")
        fcntl.fcntl(fd, _LINUX_F_SETPIPE_SZ, max(8192, int(page)))
        return True
    except (OSError, AttributeError, ValueError):
        return False


class _PersistentAlsaPlayback:
    """Single long-lived `aplay` raw PCM sink streaming keepalive frames when idle."""

    def __init__(
        self,
        card: str,
        *,
        dither_lsb: int = 1,
        popen: Callable[..., _SinkProcess] | None = None,
        decoder: Callable[[str, float], bytes | None] | None = None,
        pace_seconds: float | None = None,
    ) -> None:
        self._card = card
        self._dither_lsb = dither_lsb
        self._popen = popen
        self._decoder = decoder or decode_pcm_48k_stereo
        self._pace_seconds = pace_seconds
        self._idle_chunk = make_keepalive_pcm(
            PLAYBACK_CHUNK_FRAMES,
            PLAYBACK_CHANNELS,
            dither_lsb=dither_lsb,
        )
        self._drain_chunk = b"\x00" * PLAYBACK_CHUNK_BYTES
        self._lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._stop = threading.Event()
        self._active: _ActiveClip | None = None
        self._proc: _SinkProcess | None = None
        self._thread: threading.Thread | None = None
        self._low_latency = True
        self._alive = False
        self._atexit_registered = False

    @property
    def alive(self) -> bool:
        return self._alive and not self._stop.is_set()

    def build_argv(self, *, low_latency: bool = True) -> list[str]:
        return LinuxBackend(self._card).keepalive_argv(low_latency=low_latency)

    def _spawn(self) -> _SinkProcess | None:
        argv = self.build_argv(low_latency=self._low_latency)
        try:
            if self._popen is not None:
                return self._popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            return subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                start_new_session=True,
            )
        except OSError:
            return None

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._alive
            self._stop.clear()
            self._alive = True
            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
                name="pudgy-alsa-keepalive",
            )
            self._thread.start()
            if not self._atexit_registered:
                atexit.register(self.close)
                self._atexit_registered = True
            return True

    def _finish_active_with_error(self) -> None:
        with self._lock:
            clip = self._active
            self._active = None
        if clip is not None:
            clip.rc = 1
            clip.done.set()

    def _next_chunk(self) -> bytes:
        with self._lock:
            clip = self._active
            if clip is None:
                return self._idle_chunk
            if clip.cancelled.is_set():
                self._active = None
                clip.done.set()
                return self._idle_chunk
            if clip.pos < len(clip.data):
                end = min(len(clip.data), clip.pos + PLAYBACK_CHUNK_BYTES)
                chunk = clip.data[clip.pos : end]
                clip.pos = end
                if len(chunk) < PLAYBACK_CHUNK_BYTES:
                    chunk = chunk + b"\x00" * (PLAYBACK_CHUNK_BYTES - len(chunk))
                return chunk
            if clip.drain_remaining > 0:
                clip.drain_remaining -= 1
                return self._drain_chunk
            self._active = None
            clip.done.set()
            return self._idle_chunk

    def _run(self) -> None:
        fast_failures = 0
        try:
            while not self._stop.is_set():
                started_at = time.monotonic()
                proc = self._spawn()
                if proc is None or proc.stdin is None:
                    if proc is not None:
                        terminate_process(proc, timeout=0.5)
                    break
                with self._lock:
                    self._proc = proc
                shrunk = _shrink_pipe_bytes(proc.stdin)
                pace = (
                    self._pace_seconds
                    if self._pace_seconds is not None
                    else (0.0 if shrunk else PLAYBACK_CHUNK_FRAMES / PLAYBACK_RATE)
                )
                next_tick = time.monotonic()
                while not self._stop.is_set():
                    chunk = self._next_chunk()
                    try:
                        proc.stdin.write(chunk)
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        break
                    if proc.poll() is not None:
                        break
                    if pace > 0:
                        next_tick += pace
                        delay = next_tick - time.monotonic()
                        if delay > 0:
                            self._stop.wait(delay)
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
                terminate_process(proc, timeout=0.5)
                if self._stop.is_set():
                    break
                self._finish_active_with_error()
                uptime = time.monotonic() - started_at
                if uptime < 0.5:
                    if self._low_latency:
                        self._low_latency = False
                        continue
                    fast_failures += 1
                    if fast_failures >= 3:
                        break
                else:
                    fast_failures = 0
                self._stop.wait(0.15)
        finally:
            self._alive = False
            self._finish_active_with_error()

    def play_file(
        self,
        path: str,
        *,
        volume: float = 1.0,
        should_stop: Callable[[], bool] | None = None,
        poll_interval: float = 0.05,
        timeout: float = 120.0,
    ) -> tuple[int, bool] | None:
        """Play `path` through the persistent stream; return None if unavailable."""
        if self._stop.is_set() or not self._alive:
            return None
        if should_stop is not None and should_stop():
            return -15, True
        pcm = self._decoder(path, volume)
        if pcm is None:
            return None

        with self._play_lock:
            clip = _ActiveClip(data=pcm)
            with self._lock:
                if self._stop.is_set() or not self._alive:
                    return None
                self._active = clip
            deadline = time.monotonic() + timeout
            wait_step = poll_interval if should_stop else min(0.1, timeout)
            while not clip.done.wait(timeout=wait_step):
                if (should_stop is not None and should_stop()) or time.monotonic() > deadline:
                    clip.cancelled.set()
                    clip.done.wait(timeout=0.2)
                    return -15, True
            return clip.rc, False

    def close(self) -> None:
        """Idempotently stop the feeder thread, terminate `aplay`, and clean up."""
        self._stop.set()
        self._alive = False
        with self._lock:
            clip = self._active
            self._active = None
            proc = self._proc
            self._proc = None
            thread = self._thread
        if clip is not None:
            clip.cancelled.set()
            clip.done.set()
        if proc is not None:
            if proc.stdin is not None:
                with contextlib.suppress(OSError, ValueError):
                    proc.stdin.close()
            terminate_process(proc, timeout=0.5)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if self._atexit_registered:
            with contextlib.suppress(Exception):
                atexit.unregister(self.close)
            self._atexit_registered = False


class _DarwinAudioKeepalive:
    """Background `afplay` keepalive stream so macOS USB speakerphones stay awake."""

    def __init__(
        self,
        *,
        dither_lsb: int = 1,
        wav_seconds: float = 15.0,
        poll_interval: float = 0.1,
        popen: Callable[..., PlaybackProcess] | None = None,
    ) -> None:
        self._dither_lsb = dither_lsb
        self._wav_seconds = max(0.05, float(wav_seconds))
        self._poll_interval = max(0.005, float(poll_interval))
        self._popen = popen
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wav_path: Path | None = None
        self._proc: PlaybackProcess | None = None
        self._thread: threading.Thread | None = None
        self._alive = False
        self._atexit_registered = False

    @property
    def wav_path(self) -> Path | None:
        return self._wav_path

    @property
    def alive(self) -> bool:
        return self._alive and not self._stop.is_set()

    def _write_temp_wav(self) -> Path:
        frames = int(round(PLAYBACK_RATE * self._wav_seconds))
        pcm = make_keepalive_pcm(frames, channels=1, dither_lsb=self._dither_lsb)
        fd, raw_path = tempfile.mkstemp(prefix="pudgy-keepalive-", suffix=".wav")
        os.close(fd)
        path = Path(raw_path)
        try:
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(PLAYBACK_SAMPWIDTH)
                wf.setframerate(PLAYBACK_RATE)
                wf.writeframes(pcm)
        except Exception:
            with contextlib.suppress(OSError):
                path.unlink()
            raise
        return path

    def _spawn(self, wav_path: Path) -> PlaybackProcess | None:
        argv = ["afplay", str(wav_path)]
        try:
            if self._popen is not None:
                return self._popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            return subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            return None

    def start(self) -> bool:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self._alive
            try:
                wav_path = self._write_temp_wav()
            except Exception:
                return False
            self._wav_path = wav_path
            self._stop.clear()
            self._alive = True
            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
                name="pudgy-darwin-keepalive",
            )
            self._thread.start()
            if not self._atexit_registered:
                atexit.register(self.close)
                self._atexit_registered = True
            return True

    def _run(self) -> None:
        fast_failures = 0
        try:
            while not self._stop.is_set():
                wav = self._wav_path
                if wav is None or not wav.is_file():
                    break
                started_at = time.monotonic()
                proc = self._spawn(wav)
                if proc is None:
                    break
                with self._lock:
                    self._proc = proc
                while not self._stop.is_set():
                    rc = proc.poll()
                    if rc is not None:
                        break
                    self._stop.wait(self._poll_interval)
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                if proc.poll() is None:
                    terminate_process(proc, timeout=0.5)
                if self._stop.is_set():
                    break
                uptime = time.monotonic() - started_at
                if proc.poll() not in (0, None) and uptime < 0.5:
                    fast_failures += 1
                    if fast_failures >= 3:
                        break
                    self._stop.wait(0.2)
                else:
                    fast_failures = 0
        finally:
            self._alive = False

    def close(self) -> None:
        """Idempotently stop background `afplay` and remove the temp WAV."""
        self._stop.set()
        self._alive = False
        with self._lock:
            proc = self._proc
            self._proc = None
            thread = self._thread
            wav = self._wav_path
            self._wav_path = None
        if proc is not None:
            terminate_process(proc, timeout=0.5)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if wav is not None:
            with contextlib.suppress(OSError):
                wav.unlink()
        if self._atexit_registered:
            with contextlib.suppress(Exception):
                atexit.unregister(self.close)
            self._atexit_registered = False


def parse_alsa_card(aplay_output: str, match: str = "EMEET") -> str | None:
    """Extract `hw:<card>,0` from `aplay -l` output matching `match` (case-insensitive)."""
    needle = match.strip().lower()
    if not needle:
        return None
    for line in aplay_output.splitlines():
        if needle not in line.lower():
            continue
        m = _ALSA_CARD_RE.match(line.strip())
        if m:
            return f"hw:{m.group(1)},0"
    return None


def resolve_alsa_card(
    card: str,
    *,
    match: str = "EMEET",
    lister: Callable[[], list[str]] | None = None,
) -> str:
    """Resolve `card='auto'` via `aplay -l` matching `match`, else return `card` as-is."""
    if card.lower() != "auto":
        return card
    if lister is not None:
        lines = lister()
    else:
        try:
            res = subprocess.run(
                LinuxBackend.wrap("aplay -l"),
                capture_output=True,
                text=True,
                timeout=10,
            )
            lines = res.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            lines = []
    return parse_alsa_card("\n".join(lines), match=match) or DEFAULT_CARD


class LinuxBackend(AudioBackend):
    """Linux ALSA capture/playback wrapped in `sg audio -c`."""

    name: str = "linux"

    def __init__(self, card: str = DEFAULT_CARD, *, rate: int = RATE) -> None:
        self.card = card
        self.rate = rate
        self._sink: _PersistentAlsaPlayback | None = None

    @property
    def device_name(self) -> str:
        return self.card

    @staticmethod
    def wrap(cmd: str) -> list[str]:
        """Every ALSA call goes through sg (the unit needs no Group=audio)."""
        return ["sg", "audio", "-c", cmd]

    def keepalive_argv(self, *, low_latency: bool = True) -> list[str]:
        """argv for the persistent raw PCM sink keeping ALSA hardware awake."""
        card_q = shlex.quote(self.card)
        extra = " --buffer-time=60000 --period-time=20000" if low_latency else ""
        return self.wrap(
            f"aplay -q -D {card_q} -f S16_LE -r {PLAYBACK_RATE} "
            f"-c {PLAYBACK_CHANNELS} -t raw{extra}"
        )

    def open_playback(self, *, dither_lsb: int = 1) -> bool:
        self.close_playback()
        sink = _PersistentAlsaPlayback(self.card, dither_lsb=dither_lsb)
        if sink.start() and sink.alive:
            self._sink = sink
            return True
        sink.close()
        return False

    def close_playback(self) -> None:
        if self._sink is not None:
            self._sink.close()
            self._sink = None

    def check(self) -> None:
        if not shutil.which("sg"):
            raise BackendError("sg missing (util-linux)")
        for tool in ("arecord", "aplay"):
            if not shutil.which(tool):
                raise BackendError(f"{tool} missing (alsa-utils)")

    def capture_argv(self) -> list[str]:
        card_q = shlex.quote(self.card)
        return self.wrap(f"arecord -D {card_q} -f S16_LE -r {self.rate} -c 1 -q -t raw")

    def play_argv(
        self,
        path: str,
        volume: float = 1.0,
        raw: bool = True,
    ) -> list[str]:
        card_q = shlex.quote(self.card)
        path_q = shlex.quote(path)
        if _wav_is_48k_stereo(path) and raw:
            return self.wrap(f"aplay -q -D {card_q} {path_q}")
        af = shlex.quote(f"volume={volume},apad=pad_dur=0.25")
        return self.wrap(
            f"ffmpeg -hide_banner -loglevel error -i {path_q} -af {af} "
            f"-f alsa -ar 48000 -ac 2 {card_q}"
        )

    def capture_proc(self) -> CaptureProcess:
        return subprocess.Popen(
            self.capture_argv(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            start_new_session=True,
        )

    def play_proc(
        self,
        path: str,
        volume: float = 1.0,
        raw: bool = True,
    ) -> PlaybackProcess:
        return subprocess.Popen(
            self.play_argv(path, volume, raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        if self._sink is not None and self._sink.alive:
            res = self._sink.play_file(path, volume=volume)
            if res is not None:
                return res[0]
        return subprocess.run(
            self.play_argv(path, volume, raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        ).returncode

    def play_interruptible(
        self,
        path: str,
        *,
        volume: float = 1.0,
        raw: bool = True,
        should_stop: Callable[[], bool] | None = None,
        poll_interval: float = 0.05,
        timeout: float = 120.0,
    ) -> tuple[int, bool]:
        if self._sink is not None and self._sink.alive:
            res = self._sink.play_file(
                path,
                volume=volume,
                should_stop=should_stop,
                poll_interval=poll_interval,
                timeout=timeout,
            )
            if res is not None:
                return res
        return super().play_interruptible(
            path,
            volume=volume,
            raw=raw,
            should_stop=should_stop,
            poll_interval=poll_interval,
            timeout=timeout,
        )

    def list_devices(self) -> list[str]:
        try:
            res = subprocess.run(
                self.wrap("aplay -l"),
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return [f"aplay -l failed: {exc}"]
        return [ln for ln in res.stdout.splitlines() if ln.strip()]

    def describe(self) -> str:
        return f"linux ALSA {self.card} (sg audio)"


class DarwinBackend(AudioBackend):
    """macOS capture via ffmpeg avfoundation, playback via afplay."""

    name: str = "darwin"

    def __init__(self, device: str = DEFAULT_DARWIN_DEVICE, *, rate: int = RATE) -> None:
        self.device = device or DEFAULT_DARWIN_DEVICE
        self.rate = rate
        self._keepalive: _DarwinAudioKeepalive | None = None

    def open_playback(self, *, dither_lsb: int = 1) -> bool:
        self.close_playback()
        ka = _DarwinAudioKeepalive(dither_lsb=dither_lsb)
        if ka.start() and ka.alive:
            self._keepalive = ka
            return True
        ka.close()
        return False

    def close_playback(self) -> None:
        if self._keepalive is not None:
            self._keepalive.close()
            self._keepalive = None

    @property
    def device_name(self) -> str:
        return self.device

    def check(self) -> None:
        if not shutil.which("ffmpeg"):
            raise BackendError(MAC_FFMPEG_HINT)
        if not shutil.which("afplay"):
            raise BackendError("afplay missing (macOS AudioToolbox)")

    def capture_argv(self) -> list[str]:
        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            self.device,
            "-f",
            "s16le",
            "-ar",
            str(self.rate),
            "-ac",
            "1",
            "-",
        ]

    def capture_proc(self) -> CaptureProcess:
        return subprocess.Popen(
            self.capture_argv(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            start_new_session=True,
        )

    def play_argv(
        self,
        path: str,
        volume: float = 1.0,
        raw: bool = True,
    ) -> list[str]:
        """argv for one playback; `afplay -v` handles volume scaling natively."""
        if volume == 1.0:
            return ["afplay", path]
        return ["afplay", "-v", f"{volume:g}", path]

    def play_proc(
        self,
        path: str,
        volume: float = 1.0,
        raw: bool = True,
    ) -> PlaybackProcess:
        return subprocess.Popen(
            self.play_argv(path, volume, raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        return subprocess.run(
            self.play_argv(path, volume, raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        ).returncode

    def list_devices(self) -> list[str]:
        """avfoundation prints its device table on stderr, then fails on ''."""
        try:
            res = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-f",
                    "avfoundation",
                    "-list_devices",
                    "true",
                    "-i",
                    "",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return [f"ffmpeg -list_devices failed: {exc}"]
        lines = (res.stderr or "").splitlines()
        return [
            ln.strip()
            for ln in lines
            if "AVFoundation" in ln or "audio" in ln.lower()
        ]

    def describe(self) -> str:
        return f"macOS avfoundation {self.device} (afplay)"


def get_backend(
    name: str | None = None,
    device: str | None = None,
    *,
    card: str = DEFAULT_CARD,
    card_match: str = "EMEET",
    rate: int = RATE,
) -> AudioBackend:
    """Pick a backend: explicit name, else the running platform."""
    choice = (name or "auto").lower()
    if choice == "auto":
        choice = "darwin" if sys.platform == "darwin" else "linux"
    if choice == "darwin":
        return DarwinBackend(device or DEFAULT_DARWIN_DEVICE, rate=rate)
    if choice == "linux":
        card_spec = device if (device and device != "list") else card
        resolved_card = resolve_alsa_card(card_spec, match=card_match)
        return LinuxBackend(card=resolved_card, rate=rate)
    raise BackendError(f"unknown backend {name!r} (linux|darwin)")
