#!/usr/bin/env python3
"""Audio backends for the Pudgy voice loop (Linux ALSA / macOS AVFoundation).

Why this module exists (2026-12-03): the loop was developed on the amon-server
against a USB speakerphone (`hw:1,0`, every call wrapped in `sg audio -c`). To
iterate on a MacBook Pro, the capture/playback plumbing had to move behind one
small seam so the loop, the UI and the tests never see an ALSA literal.

The contract is deliberately tiny:

    capture_proc()              -> Popen streaming raw s16le mono 16 kHz stdout
    play(path, volume, raw)     -> int exit code
    name                        -> "linux" | "darwin"
    list_devices()              -> list[str] (human-readable, for --device list)

`raw` keeps its old meaning: "prefer the direct path for an already 48k stereo
wav" (aplay on Linux). On Darwin there is no direct-to-ALSA path, so `raw` only
selects afplay-as-is (True) versus a gain pass through ffmpeg (False).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave

RATE = 16000                 # mic sample rate, both platforms
DEFAULT_CARD = "hw:1,0"      # EMEET OfficeCore M1A on amon-server
DEFAULT_DARWIN_DEVICE = ":default"  # macOS system default audio input
MAC_FFMPEG_HINT = ("ffmpeg is required on macOS: brew install ffmpeg "
                   "(then re-run)")


class BackendError(RuntimeError):
    """A backend is unusable on this machine; the message is user-facing."""


class AudioBackend:
    """The seam: everything the loop needs from an audio device."""

    name = "base"

    def check(self) -> None:
        """Raise BackendError when the required binaries are missing."""

    def capture_proc(self) -> "subprocess.Popen[bytes]":
        raise NotImplementedError

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        raise NotImplementedError

    def list_devices(self) -> list[str]:
        return []

    def describe(self) -> str:
        """One-line device summary for logs and the dev dashboard footer."""
        return self.name


def _wav_is_48k_stereo(path: str) -> bool:
    """True for a wav aplay can take without conversion (the chime format)."""
    if not path.lower().endswith(".wav"):
        return False
    try:
        with wave.open(path) as w:
            return (w.getframerate() == 48000 and w.getnchannels() == 2
                    and w.getsampwidth() == 2)
    except Exception:
        return False


class LinuxBackend(AudioBackend):
    """The exact command strings the server has always used (2026-12-03).

    Nothing here may drift: the unit runs `pudgy_voice.py run` on this backend
    and the pinned argv are covered by tests/test_voice_backends.py.
    """

    name = "linux"

    def __init__(self, card: str = DEFAULT_CARD):
        self.card = card

    @staticmethod
    def wrap(cmd: str) -> list[str]:
        """Every ALSA call goes through sg (the unit needs no Group=audio)."""
        return ["sg", "audio", "-c", cmd]

    def check(self) -> None:
        if not shutil.which("sg"):
            raise BackendError("sg missing (util-linux)")

    def capture_argv(self) -> list[str]:
        return self.wrap(f"arecord -D {self.card} -f S16_LE -r {RATE} "
                         f"-c 1 -q -t raw")

    def play_argv(self, path: str, volume: float = 1.0,
                  raw: bool = True) -> list[str]:
        if _wav_is_48k_stereo(path) and raw:
            return self.wrap(f"aplay -q -D {self.card} {path}")
        af = f"volume={volume},apad=pad_dur=0.25"
        return self.wrap(
            f"ffmpeg -hide_banner -loglevel error -i {path} -af {af} "
            f"-f alsa -ar 48000 -ac 2 {self.card}")

    def capture_proc(self) -> "subprocess.Popen[bytes]":
        return subprocess.Popen(self.capture_argv(), stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, bufsize=0)

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        return subprocess.run(self.play_argv(path, volume, raw),
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=120).returncode

    def list_devices(self) -> list[str]:
        try:
            res = subprocess.run(self.wrap("aplay -l"), capture_output=True,
                                 text=True, timeout=15)
        except Exception as exc:
            return [f"aplay -l failed: {exc}"]
        return [ln for ln in res.stdout.splitlines() if ln.strip()]

    def describe(self) -> str:
        return f"linux ALSA {self.card} (sg audio)"


class DarwinBackend(AudioBackend):
    """macOS capture via ffmpeg avfoundation, playback via afplay.

    No sg, no arecord/aplay: `--device` picks the input (default ":default",
    macOS system default audio input; `--device list` prints what avfoundation
    offers).
    """

    name = "darwin"

    def __init__(self, device: str = DEFAULT_DARWIN_DEVICE):
        self.device = device or DEFAULT_DARWIN_DEVICE

    def check(self) -> None:
        if not shutil.which("ffmpeg"):
            raise BackendError(MAC_FFMPEG_HINT)

    def capture_argv(self) -> list[str]:
        return ["ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "avfoundation", "-i", self.device,
                "-f", "s16le", "-ar", str(RATE), "-ac", "1", "-"]

    def capture_proc(self) -> "subprocess.Popen[bytes]":
        return subprocess.Popen(self.capture_argv(),
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, bufsize=0)

    def play_argv(self, path: str, volume: float = 1.0,
                  raw: bool = True) -> list[str]:
        """argv for one playback; gain (chimes) is applied by ffmpeg first."""
        return ["afplay", path]

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        if volume == 1.0:
            return subprocess.run(["afplay", path],
                                  stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL,
                                  timeout=120).returncode
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        try:
            gain = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
                 "-af", f"volume={volume}", "-ar", "48000", "-ac", "2",
                 "-c:a", "pcm_s16le", "-y", tmp],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=120)
            if gain.returncode != 0 or not os.path.exists(tmp):
                return gain.returncode or 1
            return subprocess.run(["afplay", tmp], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL,
                                  timeout=120).returncode
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def list_devices(self) -> list[str]:
        """avfoundation prints its device table on stderr, then fails on ""."""
        try:
            res = subprocess.run(
                ["ffmpeg", "-hide_banner", "-f", "avfoundation",
                 "-list_devices", "true", "-i", ""],
                capture_output=True, text=True, timeout=20)
        except Exception as exc:
            return [f"ffmpeg -list_devices failed: {exc}"]
        lines = (res.stderr or "").splitlines()
        return [ln.strip() for ln in lines if "AVFoundation" in ln
                or "audio" in ln.lower()]

    def describe(self) -> str:
        return f"macOS avfoundation {self.device} (afplay)"


def get_backend(name: str | None = None,
                device: str | None = None) -> AudioBackend:
    """Pick a backend: explicit name, else the running platform.

    `name` accepts "linux", "darwin" or None/"auto". `device` is the macOS
    avfoundation input spec (":default", ":0", ":1", or an exact device name with ":N").
    """
    choice = (name or "auto").lower()
    if choice == "auto":
        choice = "darwin" if sys.platform == "darwin" else "linux"
    if choice == "darwin":
        return DarwinBackend(device or DEFAULT_DARWIN_DEVICE)
    if choice == "linux":
        return LinuxBackend()
    raise BackendError(f"unknown backend {name!r} (linux|darwin)")
