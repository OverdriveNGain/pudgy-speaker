"""Cached ffmpeg chime rendering and playback."""
from __future__ import annotations

import contextlib
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pudgy.audio import is_pcm_wav
from pudgy.backends import AudioBackend
from pudgy.config import ChimeDirection, Settings
from pudgy.logging import VoiceLogger


class ChimePlayerProto(Protocol):
    """Minimal interface for playing named chimes."""

    def play(self, direction: ChimeDirection = "up") -> int: ...


class ChimeManager:
    """Renders cached 48 kHz stereo chimes via ffmpeg and plays them through AudioBackend."""

    def __init__(
        self,
        settings: Settings,
        backend: AudioBackend,
        logger: VoiceLogger,
        *,
        runner: Callable[..., object] = subprocess.run,
    ) -> None:
        self._settings = settings
        self._backend = backend
        self._logger = logger
        self._runner = runner

    def path_for(self, direction: ChimeDirection) -> Path:
        if direction == "down":
            return self._settings.chime_down_path
        if direction == "ack":
            return self._settings.chime_ack_path
        return self._settings.chime_up_path

    def build_ffmpeg_argv(self, direction: ChimeDirection, out_path: Path) -> list[str]:
        """Build argv (no shell=True) for rendering a 48 kHz stereo PCM chime wav."""
        base = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if direction == "ack":
            inputs = [
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1046:duration=0.18",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
            ]
            flt = (
                "[0]volume=6.0,asplit=2[a][b];"
                "[a]adelay=0|0[aa];[b]adelay=700|700[bb];"
                "[aa][bb]amix=inputs=2:duration=longest:dropout_transition=0,"
                "volume=1.4,apad=pad_dur=0.15[aout]"
            )
            dur = "1.0"
        elif direction == "down":
            inputs = [
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1568:duration=0.16",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1046:duration=0.20",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
            ]
            flt = "[0][1]concat=n=2:v=0:a=1,volume=6.0,volume=1.1,apad=pad_dur=0.22[aout]"
            dur = "0.62"
        else:
            inputs = [
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1046:duration=0.18",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1568:duration=0.22",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
            ]
            flt = (
                "[0][1]concat=n=2:v=0:a=1,volume=6.0,asplit=2[a][b];"
                "[a]adelay=0|0[aa];[b]adelay=700|700[bb];"
                "[aa][bb]amix=inputs=2:duration=longest:dropout_transition=0,"
                "volume=1.4,apad=pad_dur=0.25[aout]"
            )
            dur = "1.3"
        return [
            *base,
            *inputs,
            "-filter_complex",
            flt,
            "-map",
            "[aout]",
            "-t",
            dur,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(out_path),
        ]

    def ensure(self, direction: ChimeDirection = "up") -> Path | None:
        """Render the chime wav if missing, corrupt, or stale; return None on render error."""
        path = self.path_for(direction)
        ver_file = path.with_name(path.name + ".version")
        need = True
        try:
            need = ver_file.read_text(encoding="utf-8").strip() != self._settings.chime_ver
        except OSError:
            need = True
        if not need and not is_pcm_wav(path, rate=48000, channels=2, sampwidth=2):
            need = True
        if need:
            self._settings.state_dir.mkdir(parents=True, exist_ok=True)
            argv = self.build_ffmpeg_argv(direction, path)
            try:
                self._runner(argv, check=True, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError) as exc:
                self._logger.log(f"chime: render failed ({direction}): {exc}")
                return None
            with contextlib.suppress(OSError):
                ver_file.write_text(self._settings.chime_ver + "\n", encoding="utf-8")
        return path

    def play(self, direction: ChimeDirection = "up") -> int:
        """Ensure the chime exists and play it at `chime_volume`."""
        path = self.ensure(direction)
        if path is None:
            return -1
        return self._backend.play(
            str(path),
            volume=self._settings.chime_volume,
            raw=False,
        )

    def regenerate_and_play_all(
        self,
        *,
        pause: Callable[[float], None] = time.sleep,
    ) -> int:
        """CLI `chime` subcommand: delete cached down/up/ack wavs, re-render, and play all."""
        rc = 0
        for direction in ("down", "up", "ack"):
            dir_lit: ChimeDirection = direction
            path = self.path_for(dir_lit)
            if path.exists():
                path.unlink()
            rc |= self.play(dir_lit)
            pause(0.4)
        return rc
