"""Audio backends for the Pudgy voice loop (Linux ALSA / macOS AVFoundation)."""
from __future__ import annotations

import contextlib
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol

from pudgy.audio import is_pcm_wav

RATE: int = 16000  # mic sample rate, both platforms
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
    return is_pcm_wav(path, rate=48000, channels=2, sampwidth=2)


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

    @property
    def device_name(self) -> str:
        return self.card

    @staticmethod
    def wrap(cmd: str) -> list[str]:
        """Every ALSA call goes through sg (the unit needs no Group=audio)."""
        return ["sg", "audio", "-c", cmd]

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
        return subprocess.run(
            self.play_argv(path, volume, raw),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        ).returncode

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
