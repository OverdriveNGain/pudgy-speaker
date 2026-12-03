"""Local Piper TTS synthesis (with sentence pipelining) and translation/fallback hooks."""
from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, cast

from pudgy.backends import AudioBackend
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from pudgy.text import split_sentences


class NestSayProto(Protocol):
    """Optional external helper module (`~/.openclaw/workspace/scripts/nest_say.py`)."""

    MEDIA_DIR: str

    def looks_tagalog(self, text: str) -> bool: ...

    def translate_to_english(self, text: str) -> str | None: ...

    def normalize_for_tts(self, text: str) -> str: ...

    def tts(self, text: str, voice: str, out_wav: str) -> object: ...

    def to_mp3(self, in_wav: str, out_mp3: str) -> object: ...


def _write_silence_wav(path: Path, seconds: float, rate: int) -> bool:
    try:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x00\x00" * int(rate * seconds))
    except (OSError, wave.Error):
        return False
    return True


def _sleep_interruptible(
    seconds: float,
    should_stop: Callable[[], bool] | None,
    *,
    step: float = 0.05,
) -> bool:
    """Sleep up to `seconds`, returning True immediately if `should_stop()` fires."""
    if seconds <= 0:
        return bool(should_stop and should_stop())
    deadline = time.monotonic() + seconds
    while True:
        if should_stop is not None and should_stop():
            return True
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False
        time.sleep(min(step, rem))


class Speaker:
    """Speech synthesizer/player: pipelined Piper primary with optional fallback."""

    def __init__(
        self,
        settings: Settings,
        backend: AudioBackend,
        state: LoopState,
        logger: VoiceLogger,
        *,
        nest_say_loader: Callable[[], NestSayProto | None] | None = None,
        runner: Callable[..., subprocess.CompletedProcess[bytes]] | None = None,
        text_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        which: Callable[[str], str | None] = shutil.which,
        perf_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._backend = backend
        self._state = state
        self._logger = logger
        self._nest_say_loader = nest_say_loader
        self._runner = runner or subprocess.run
        self._text_runner = text_runner or subprocess.run
        self._which = which
        self._perf_clock = perf_clock

    def _load_nest_say(self) -> NestSayProto | None:
        if self._nest_say_loader is not None:
            return self._nest_say_loader()
        scripts_dir = str(self._settings.workspace_dir / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        try:
            import nest_say

            return cast(NestSayProto, nest_say)
        except Exception as exc:  # optional external workspace module
            self._logger.log(f"translate skipped: {exc}")
            return None

    def _translate_via_cmd(self, text: str) -> str | None:
        tpl = self._settings.translate_cmd
        if not tpl:
            return None
        argv = [tok.replace("{text}", text) for tok in shlex.split(tpl)]
        try:
            res = self._text_runner(argv, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as exc:
            self._logger.log(f"translate cmd failed: {exc}")
            return None
        if res.returncode != 0:
            self._logger.log(f"translate cmd exited rc={res.returncode}")
            return None
        out = (res.stdout or "").strip()
        return out or None

    def _translate_if_tagalog(
        self,
        text: str,
        nest_say: NestSayProto | None,
    ) -> str:
        """Translate replies via configured CLI hook or nest_say, always returning text."""
        if self._settings.translate_cmd:
            translated = self._translate_via_cmd(text)
            if translated:
                return translated
            return text
        if nest_say is None:
            return text
        try:
            if nest_say.looks_tagalog(text):
                translated = nest_say.translate_to_english(text) or text
                self._logger.log(f"spoken (translated): {translated[:120]!r}")
                return translated
        except Exception as exc:
            self._logger.log(f"translate skipped: {exc}")
        return text

    def _piper_executable(self) -> str | None:
        exe = self._which("piper") or os.path.expanduser("~/.local/bin/piper")
        if not os.path.exists(exe) or not self._settings.piper_model_path.exists():
            return None
        return exe

    def piper_wav(self, text: str, out_wav: Path) -> bool:
        """Render `text` to `out_wav` via local Piper binary. Returns False if unavailable."""
        exe = self._piper_executable()
        if exe is None:
            return False
        try:
            res = self._runner(
                [
                    exe,
                    "--model",
                    str(self._settings.piper_model_path),
                    "--output_file",
                    str(out_wav),
                ],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=120,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000

    def synthesize(self, text: str, out_wav: Path) -> bool:
        """Render `text` to one wav with an audible gap between sentences."""
        parts = split_sentences(text)
        if len(parts) <= 1:
            return self.piper_wav(text, out_wav)
        tmp = self._settings.state_dir / "parts"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            tmp.mkdir(parents=True, exist_ok=True)
            files: list[Path] = []
            gap = tmp / "gap.wav"
            for idx, part in enumerate(parts):
                piece = tmp / f"p{idx}.wav"
                if not self.piper_wav(part, piece):
                    return self.piper_wav(text, out_wav)
                if idx == 0:
                    with wave.open(str(piece), "rb") as w:
                        rate = w.getframerate()
                    if not _write_silence_wav(gap, self._settings.sentence_gap, rate):
                        return self.piper_wav(text, out_wav)
                files.append(piece)
                if idx < len(parts) - 1:
                    files.append(gap)
            lst = tmp / "list.txt"
            lst.write_text(
                "".join(
                    "file '{}'\n".format(str(f).replace("'", "'\\''"))
                    for f in files
                ),
                encoding="utf-8",
            )
            res = self._runner(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(lst),
                    "-c",
                    "copy",
                    "-y",
                    str(out_wav),
                ],
                capture_output=True,
                timeout=120,
            )
            ok = res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000
            self._logger.log(
                f"synthesize: {len(parts)} sentences, gap={self._settings.sentence_gap}s, ok={ok}"
            )
            return ok
        except Exception as exc:
            self._logger.log(f"synthesize failed ({exc}), single-pass fallback")
            return self.piper_wav(text, out_wav)

    def _speak_pipelined(
        self,
        parts: list[str],
        timing: dict[str, float] | None,
        t_render: float,
        should_stop: Callable[[], bool] | None,
    ) -> bool:
        """Render sentence `i+1` concurrently while playing sentence `i`."""
        tmp = self._settings.state_dir / "parts"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        first_wav = tmp / "p0.wav"
        if not self.piper_wav(parts[0], first_wav):
            return False
        if timing is not None:
            timing["tts"] = self._perf_clock() - t_render
        t_play = self._perf_clock()
        current_wav: Path | None = first_wav

        with ThreadPoolExecutor(max_workers=1) as pool:
            for idx in range(len(parts)):
                if should_stop is not None and should_stop():
                    break
                if current_wav is None:
                    break
                next_future: Future[bool] | None = None
                next_wav: Path | None = None
                if idx + 1 < len(parts):
                    next_wav = tmp / f"p{idx + 1}.wav"
                    next_future = pool.submit(self.piper_wav, parts[idx + 1], next_wav)

                _, interrupted = self._backend.play_interruptible(
                    str(current_wav),
                    should_stop=should_stop,
                )
                if interrupted:
                    if next_future is not None:
                        next_future.cancel()
                    break
                if next_future is None or next_wav is None:
                    break
                if _sleep_interruptible(self._settings.sentence_gap, should_stop):
                    next_future.cancel()
                    break
                if not next_future.result():
                    self._logger.log(f"speak: sentence {idx + 2} render failed")
                    break
                current_wav = next_wav

        if timing is not None:
            timing["play"] = self._perf_clock() - t_play
        return True

    def _speak_darwin_say(
        self,
        say_bin: str,
        spoken: str,
        timing: dict[str, float] | None,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        """Dev fallback on macOS using built-in `/usr/bin/say` when Piper is missing."""
        if should_stop is not None and should_stop():
            return
        if timing is not None:
            timing["tts"] = 0.0
        t_play = self._perf_clock()
        try:
            self._runner([say_bin, spoken], capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            self._logger.log(f"speak: macOS say fallback failed: {exc}")
            return
        if timing is not None:
            timing["play"] = self._perf_clock() - t_play
        self._logger.log("speak: macOS say fallback")

    def speak(
        self,
        text: str,
        timing: dict[str, float] | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """Render and play `text`, pipelining Piper sentences with fallback support."""
        self._settings.state_dir.mkdir(parents=True, exist_ok=True)
        self._state.set_phase(Phase.SPEAK)
        t_render = self._perf_clock()
        nest_say = None if self._settings.translate_cmd else self._load_nest_say()
        spoken = self._translate_if_tagalog(text, nest_say)

        parts = split_sentences(spoken)
        if len(parts) > 1 and self._piper_executable() is not None and self._speak_pipelined(
            parts, timing, t_render, should_stop
        ):
            return

        primary_wav = self._settings.state_dir / "tts.wav"
        if self.piper_wav(spoken, primary_wav):
            if timing is not None:
                timing["tts"] = self._perf_clock() - t_render
            t_play = self._perf_clock()
            self._backend.play_interruptible(str(primary_wav), should_stop=should_stop)
            if timing is not None:
                timing["play"] = self._perf_clock() - t_play
            return

        if nest_say is None:
            nest_say = self._load_nest_say()
        if nest_say is None:
            if self._backend.name == "darwin":
                say_bin = self._which("say")
                if say_bin is not None:
                    self._speak_darwin_say(say_bin, spoken, timing, should_stop)
                    return
            self._logger.log("speak: piper failed and nest_say unavailable")
            return

        media_dir = Path(nest_say.MEDIA_DIR)
        media_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        fallback_wav = media_dir / f"m1a-{stamp}.wav"
        fallback_mp3 = media_dir / f"m1a-{stamp}.mp3"
        try:
            normalized = nest_say.normalize_for_tts(spoken)
            final_text = self._translate_if_tagalog(normalized, nest_say)
            nest_say.tts(final_text, "tide", str(fallback_wav))
            nest_say.to_mp3(str(fallback_wav), str(fallback_mp3))
            if timing is not None:
                timing["tts"] = self._perf_clock() - t_render
            t_play = self._perf_clock()
            self._backend.play_interruptible(str(fallback_mp3), should_stop=should_stop)
            if timing is not None:
                timing["play"] = self._perf_clock() - t_play
        finally:
            for path in (fallback_wav, fallback_mp3):
                with contextlib.suppress(OSError):
                    path.unlink()
