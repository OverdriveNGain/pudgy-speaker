"""Local Piper TTS synthesis (with sentence pipelining) and translation/fallback hooks."""
from __future__ import annotations

import contextlib
import json
import os
import select
import shlex
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, cast

from pudgy.backends import AudioBackend, PlaybackProcess, terminate_process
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


class _WritableBytesProto(Protocol):
    def write(self, data: bytes, /) -> object: ...

    def flush(self) -> object: ...

    def close(self) -> object: ...


class _ReadableBytesProto(Protocol):
    def readline(self) -> bytes: ...


class _WarmPiperProcProto(Protocol):
    """Minimal subprocess surface for a persistent `piper --json-input` worker."""

    @property
    def stdin(self) -> _WritableBytesProto | None: ...

    @property
    def stdout(self) -> _ReadableBytesProto | None: ...

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


WarmPiperPopen = Callable[[list[str]], _WarmPiperProcProto]


def _default_warm_piper_popen(argv: list[str]) -> _WarmPiperProcProto:
    return subprocess.Popen(
        argv,
        bufsize=0,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


class _WarmPiperWorker:
    """Keeps one `piper --json-input` subprocess warm in RAM to avoid ONNX cold-start."""

    def __init__(
        self,
        settings: Settings,
        logger: VoiceLogger,
        *,
        popen: WarmPiperPopen | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._popen = popen or _default_warm_piper_popen
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._proc: _WarmPiperProcProto | None = None
        self._proc_exe: str | None = None
        self._read_buf = bytearray()
        self._disabled = False
        self._ever_succeeded = False

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._proc_exe = None
        self._read_buf.clear()
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()
        terminate_process(proc, timeout=2.0)

    def _ensure_proc_locked(self, exe: str) -> _WarmPiperProcProto | None:
        if self._disabled:
            return None
        if self._proc is not None and self._proc.poll() is None and self._proc_exe == exe:
            return self._proc
        self._close_locked()
        parts_dir = self._settings.state_dir / "warm_piper"
        parts_dir.mkdir(parents=True, exist_ok=True)
        argv = [
            exe,
            "--model",
            str(self._settings.piper_model_path),
            "--json-input",
            "--output_dir",
            str(parts_dir),
        ]
        try:
            proc = self._popen(argv)
        except OSError as exc:
            self._logger.log(f"tts: warm piper failed to start ({exc}), disabling warm mode")
            self._disabled = True
            return None
        if proc.stdin is None or proc.stdout is None:
            terminate_process(proc, timeout=1.0)
            self._disabled = True
            return None
        self._proc = proc
        self._proc_exe = exe
        self._read_buf.clear()
        return proc

    def _read_line_locked(self, proc: _WarmPiperProcProto, timeout: float) -> str | None:
        stdout = proc.stdout
        if stdout is None:
            return None
        fileno_fn = getattr(stdout, "fileno", None)
        fd: int | None = None
        if callable(fileno_fn):
            try:
                raw_fd = fileno_fn()
                if isinstance(raw_fd, int) and raw_fd >= 0:
                    fd = raw_fd
            except (OSError, ValueError):
                fd = None
        if fd is None:
            raw_line = stdout.readline()
            return raw_line.decode("utf-8", errors="replace") if raw_line else None

        deadline = self._monotonic() + max(0.05, timeout)
        while True:
            nl_idx = self._read_buf.find(b"\n")
            if nl_idx != -1:
                line_bytes = bytes(self._read_buf[: nl_idx + 1])
                del self._read_buf[: nl_idx + 1]
                return line_bytes.decode("utf-8", errors="replace")
            rem = deadline - self._monotonic()
            if rem <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                if not self._read_buf:
                    return None
                line_bytes = bytes(self._read_buf)
                self._read_buf.clear()
                return line_bytes.decode("utf-8", errors="replace")
            self._read_buf.extend(chunk)

    def _try_once_locked(self, exe: str, text: str, out_wav: Path, timeout: float) -> bool:
        proc = self._ensure_proc_locked(exe)
        if proc is None or proc.stdin is None:
            return False
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            out_wav.unlink()
        clean_text = " ".join(text.splitlines()).strip()
        payload = (
            json.dumps({"text": clean_text, "output_file": str(out_wav)}) + "\n"
        ).encode("utf-8")
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            line = self._read_line_locked(proc, timeout)
        except OSError:
            return False
        if line is None:
            return False
        if out_wav.exists() and out_wav.stat().st_size > 1000:
            return True
        candidate = line.strip()
        if candidate:
            cand_path = Path(candidate)
            if cand_path.exists() and cand_path.stat().st_size > 1000:
                if cand_path != out_wav:
                    os.replace(cand_path, out_wav)
                return True
        return False

    def warm(self, exe: str) -> bool:
        """Spawn the persistent Piper worker early so the voice ONNX stays cached."""
        with self._lock:
            return self._ensure_proc_locked(exe) is not None

    def synthesize(self, exe: str, text: str, out_wav: Path, *, timeout: float = 30.0) -> bool:
        """Render `text` into `out_wav` via the warm worker (with safe one-shot fallback)."""
        with self._lock:
            if self._disabled:
                return False
            if self._try_once_locked(exe, text, out_wav, timeout):
                self._ever_succeeded = True
                return True
            self._close_locked()
            if self._ever_succeeded:
                if self._try_once_locked(exe, text, out_wav, timeout):
                    return True
                self._close_locked()
            else:
                self._disabled = True
                self._logger.log(
                    "tts: warm piper unavailable (--json-input), falling back to one-shot piper"
                )
            return False

    def close(self) -> None:
        """Shut down the persistent Piper worker cleanly."""
        with self._lock:
            self._close_locked()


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
        popen: Callable[..., PlaybackProcess] | None = None,
        piper_popen: WarmPiperPopen | None = None,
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
        self._popen = popen
        self._which = which
        self._perf_clock = perf_clock
        use_warm = settings.piper_warm and (runner is None or piper_popen is not None)
        self._warm_piper: _WarmPiperWorker | None = (
            _WarmPiperWorker(settings, logger, popen=piper_popen) if use_warm else None
        )

    def warm(self) -> bool:
        """Preload the persistent Piper worker if configured and binary/model exist."""
        if self._warm_piper is None:
            return False
        exe = self._piper_executable()
        if exe is None:
            return False
        return self._warm_piper.warm(exe)

    def close(self) -> None:
        """Release any warm TTS background process."""
        if self._warm_piper is not None:
            self._warm_piper.close()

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
        """Render `text` to `out_wav` via warm Piper worker or one-shot binary fallback."""
        exe = self._piper_executable()
        if exe is None:
            return False
        if self._warm_piper is not None and self._warm_piper.synthesize(exe, text, out_wav):
            return True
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
    ) -> tuple[bool, bool]:
        """Render sentence `i+1` concurrently while playing sentence `i`.

        Returns `(handled, interrupted)`.
        """
        if should_stop is not None and should_stop():
            return True, True
        tmp = self._settings.state_dir / "parts"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        first_wav = tmp / "p0.wav"
        if not self.piper_wav(parts[0], first_wav):
            return False, False
        if timing is not None:
            timing["tts"] = self._perf_clock() - t_render
        t_play = self._perf_clock()
        current_wav: Path | None = first_wav
        interrupted = False

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            for idx in range(len(parts)):
                if should_stop is not None and should_stop():
                    interrupted = True
                    break
                if current_wav is None:
                    break
                next_future: Future[bool] | None = None
                next_wav: Path | None = None
                if idx + 1 < len(parts):
                    next_wav = tmp / f"p{idx + 1}.wav"
                    next_future = pool.submit(self.piper_wav, parts[idx + 1], next_wav)

                _, play_interrupted = self._backend.play_interruptible(
                    str(current_wav),
                    should_stop=should_stop,
                )
                if play_interrupted:
                    if next_future is not None:
                        next_future.cancel()
                    interrupted = True
                    break
                if next_future is None or next_wav is None:
                    break
                if _sleep_interruptible(self._settings.sentence_gap, should_stop):
                    next_future.cancel()
                    interrupted = True
                    break
                if not next_future.result():
                    self._logger.log(f"speak: sentence {idx + 2} render failed")
                    break
                current_wav = next_wav
        finally:
            pool.shutdown(wait=not interrupted, cancel_futures=True)

        if timing is not None:
            timing["play"] = self._perf_clock() - t_play
        return True, interrupted

    def _speak_darwin_say(
        self,
        say_bin: str,
        spoken: str,
        timing: dict[str, float] | None,
        should_stop: Callable[[], bool] | None,
    ) -> bool:
        """Dev fallback on macOS using built-in `/usr/bin/say` when Piper is missing."""
        if should_stop is not None and should_stop():
            return True
        if timing is not None:
            timing["tts"] = 0.0
        t_play = self._perf_clock()
        interrupted = False
        if should_stop is None:
            try:
                self._runner([say_bin, spoken], capture_output=True, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                self._logger.log(f"speak: macOS say fallback failed: {exc}")
                return False
        else:
            try:
                if self._popen is not None:
                    proc = self._popen(
                        [say_bin, spoken],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    proc = subprocess.Popen(
                        [say_bin, spoken],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
            except OSError as exc:
                self._logger.log(f"speak: macOS say fallback failed: {exc}")
                return False
            deadline = time.monotonic() + 120.0
            while proc.poll() is None:
                if should_stop() or time.monotonic() > deadline:
                    terminate_process(proc, timeout=2.0)
                    interrupted = True
                    break
                time.sleep(0.05)
        if timing is not None:
            timing["play"] = self._perf_clock() - t_play
        self._logger.log("speak: macOS say fallback")
        return interrupted

    def speak(
        self,
        text: str,
        timing: dict[str, float] | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Render and play `text`, pipelining Piper sentences with fallback support.

        Returns True when playback was interrupted early by `should_stop`.
        """
        if should_stop is not None and should_stop():
            return True
        self._settings.state_dir.mkdir(parents=True, exist_ok=True)
        self._state.set_phase(Phase.SPEAK)
        t_render = self._perf_clock()
        nest_say_tried = not bool(self._settings.translate_cmd)
        nest_say = self._load_nest_say() if nest_say_tried else None
        spoken = self._translate_if_tagalog(text, nest_say)
        already_translated = bool(self._settings.translate_cmd) or (nest_say is not None)

        parts = split_sentences(spoken)
        if len(parts) > 1 and self._piper_executable() is not None:
            handled, interrupted = self._speak_pipelined(
                parts, timing, t_render, should_stop
            )
            if handled:
                return interrupted

        primary_wav = self._settings.state_dir / "tts.wav"
        if self.piper_wav(spoken, primary_wav):
            if timing is not None:
                timing["tts"] = self._perf_clock() - t_render
            t_play = self._perf_clock()
            _, interrupted = self._backend.play_interruptible(
                str(primary_wav), should_stop=should_stop
            )
            if timing is not None:
                timing["play"] = self._perf_clock() - t_play
            return interrupted

        if should_stop is not None and should_stop():
            return True

        if nest_say is None and not nest_say_tried:
            nest_say = self._load_nest_say()
        if nest_say is None:
            if self._backend.name == "darwin":
                say_bin = self._which("say")
                if say_bin is not None:
                    return self._speak_darwin_say(say_bin, spoken, timing, should_stop)
            self._logger.log("speak: piper failed and nest_say unavailable")
            return False

        media_dir = Path(nest_say.MEDIA_DIR)
        media_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        fallback_wav = media_dir / f"m1a-{stamp}.wav"
        fallback_mp3 = media_dir / f"m1a-{stamp}.mp3"
        try:
            normalized = nest_say.normalize_for_tts(spoken)
            final_text = (
                normalized
                if already_translated
                else self._translate_if_tagalog(normalized, nest_say)
            )
            nest_say.tts(final_text, "tide", str(fallback_wav))
            nest_say.to_mp3(str(fallback_wav), str(fallback_mp3))
            if timing is not None:
                timing["tts"] = self._perf_clock() - t_render
            t_play = self._perf_clock()
            _, interrupted = self._backend.play_interruptible(
                str(fallback_mp3), should_stop=should_stop
            )
            if timing is not None:
                timing["play"] = self._perf_clock() - t_play
            return interrupted
        finally:
            for path in (fallback_wav, fallback_mp3):
                with contextlib.suppress(OSError):
                    path.unlink()
