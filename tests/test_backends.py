"""Tests for Linux ALSA and macOS AVFoundation audio backends."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from pudgy.backends import (
    DEFAULT_CARD,
    DEFAULT_DARWIN_DEVICE,
    BackendError,
    DarwinBackend,
    LinuxBackend,
    PlaybackProcess,
    _wav_is_48k_stereo,
    get_backend,
    parse_alsa_card,
    resolve_alsa_card,
    terminate_process,
)
from tests.conftest import FakeAudioBackend, FakeProc, FakeStdout


class TestBackendSelection:
    def test_explicit_linux_and_darwin(self) -> None:
        linux = get_backend("linux")
        assert isinstance(linux, LinuxBackend)
        assert linux.name == "linux"

        darwin = get_backend("darwin")
        assert isinstance(darwin, DarwinBackend)
        assert darwin.name == "darwin"
        assert darwin.device == DEFAULT_DARWIN_DEVICE

    def test_darwin_device_override_and_empty_fallback(self) -> None:
        b1 = get_backend("darwin", ":2")
        assert isinstance(b1, DarwinBackend) and b1.device == ":2"
        b2 = get_backend("darwin", "")
        assert isinstance(b2, DarwinBackend) and b2.device == ":default"

    def test_auto_follows_platform(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        assert isinstance(get_backend(None), DarwinBackend)
        monkeypatch.setattr(sys, "platform", "linux")
        assert isinstance(get_backend(None), LinuxBackend)

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(BackendError):
            get_backend("windows")

    def test_linux_honors_device_override_except_list(self) -> None:
        custom = get_backend("linux", "hw:2,0")
        assert isinstance(custom, LinuxBackend)
        assert custom.card == "hw:2,0"

        listed = get_backend("linux", "list", card="hw:3,0")
        assert isinstance(listed, LinuxBackend)
        assert listed.card == "hw:3,0"


class TestLinuxArgvPinned:
    def test_capture_argv(self) -> None:
        b = LinuxBackend()
        assert b.capture_argv() == [
            "sg",
            "audio",
            "-c",
            "arecord -D hw:1,0 -f S16_LE -r 16000 -c 1 -q -t raw",
        ]

    def test_play_argv_aplay_for_48k_stereo_wav(self, tmp_path: Path) -> None:
        wav = tmp_path / "x.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x00\x00\x00\x00" * 10)
        b = LinuxBackend()
        assert b.play_argv(str(wav), 0.6, True) == [
            "sg",
            "audio",
            "-c",
            f"aplay -q -D hw:1,0 {wav}",
        ]

    def test_play_argv_ffmpeg_for_chime(self) -> None:
        b = LinuxBackend()
        assert b.play_argv("/tmp/x.wav", 0.6, False) == [
            "sg",
            "audio",
            "-c",
            "ffmpeg -hide_banner -loglevel error -i /tmp/x.wav "
            "-af volume=0.6,apad=pad_dur=0.25 -f alsa -ar 48000 -ac 2 hw:1,0",
        ]

    def test_shell_quotes_paths_with_spaces(self) -> None:
        b = LinuxBackend("hw:3,0")
        argv = b.play_argv("/tmp/my note.wav", 1.0, False)
        assert "'/tmp/my note.wav'" in argv[-1]
        assert "hw:3,0" in b.capture_argv()[-1]
        assert "hw:1,0" in LinuxBackend().describe()


class TestDarwinBackend:
    def test_argv_and_no_sg(self) -> None:
        b = DarwinBackend(":1")
        assert b.capture_argv() == [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            ":1",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-",
        ]
        assert b.play_argv("/tmp/x.wav", 1.0, True) == ["afplay", "/tmp/x.wav"]
        assert b.play_argv("/tmp/x.wav", 0.6, False) == ["afplay", "-v", "0.6", "/tmp/x.wav"]
        assert "sg" not in b.capture_argv()
        assert ":1" in b.describe()

    def test_capture_proc_detaches_stdin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: dict[str, object] = {}
        fake_proc = FakeProc(FakeStdout(b""))

        def fake_popen(argv: list[str], **kwargs: object) -> FakeProc:
            seen["argv"] = argv
            seen["kwargs"] = kwargs
            return fake_proc

        monkeypatch.setattr(subprocess, "Popen", fake_popen)
        assert DarwinBackend(":1").capture_proc() is fake_proc
        assert isinstance(seen["kwargs"], dict)
        assert seen["kwargs"]["stdin"] is subprocess.DEVNULL

    def test_play_uses_native_afplay_volume_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        class Res:
            returncode = 0

        def fake_run(argv: list[str], **kwargs: object) -> Res:
            calls.append(argv)
            return Res()

        monkeypatch.setattr(subprocess, "run", fake_run)
        b = DarwinBackend(":1")
        assert b.play("/tmp/a.wav", volume=1.0) == 0
        assert calls[-1] == ["afplay", "/tmp/a.wav"]

        calls.clear()
        assert b.play("/tmp/a.wav", volume=0.6) == 0
        assert calls == [["afplay", "-v", "0.6", "/tmp/a.wav"]]


class TestBackendChecks:
    def test_linux_check_raises_when_sg_or_alsa_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shutil, "which", lambda name: None)
        with pytest.raises(BackendError, match="sg missing"):
            LinuxBackend().check()

        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: "/usr/bin/sg" if name == "sg" else None,
        )
        with pytest.raises(BackendError, match="arecord missing"):
            LinuxBackend().check()

        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: f"/usr/bin/{name}" if name in ("sg", "arecord") else None,
        )
        with pytest.raises(BackendError, match="aplay missing"):
            LinuxBackend().check()

    def test_darwin_check_hints_brew_and_checks_afplay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shutil, "which", lambda name: None)
        with pytest.raises(BackendError, match="brew install ffmpeg"):
            DarwinBackend().check()

        monkeypatch.setattr(
            shutil,
            "which",
            lambda name: "/opt/homebrew/bin/ffmpeg" if name == "ffmpeg" else None,
        )
        with pytest.raises(BackendError, match="afplay missing"):
            DarwinBackend().check()

    def test_darwin_check_passes_with_ffmpeg_and_afplay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(shutil, "which", lambda name: f"/opt/homebrew/bin/{name}")
        DarwinBackend().check()


def test_wav_is_48k_stereo_probe(tmp_path: Path) -> None:
    good = tmp_path / "good.wav"
    with wave.open(str(good), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(b"\x00\x00\x00\x00")
    assert _wav_is_48k_stereo(str(good))

    mono = tmp_path / "mono.wav"
    with wave.open(str(mono), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00")
    assert not _wav_is_48k_stereo(str(mono))
    assert not _wav_is_48k_stereo(str(tmp_path / "x.mp3"))
    assert not _wav_is_48k_stereo(str(tmp_path / "missing.wav"))


def test_parse_and_resolve_alsa_card() -> None:
    sample = (
        "**** List of CAPTURE Hardware Devices ****\n"
        "card 0: PCH [HDA Intel PCH], device 0: ALC897 Analog [ALC897 Analog]\n"
        "card 2: M1A [EMEET OfficeCore M1A], device 0: USB Audio [USB Audio]\n"
    )
    assert parse_alsa_card(sample, "EMEET") == "hw:2,0"
    assert parse_alsa_card(sample, "missing") is None
    assert resolve_alsa_card("hw:4,0") == "hw:4,0"
    assert resolve_alsa_card("auto", match="EMEET", lister=lambda: sample.splitlines()) == "hw:2,0"
    assert (
        resolve_alsa_card("auto", match="NOPE", lister=lambda: sample.splitlines())
        == DEFAULT_CARD
    )


def test_play_interruptible_terminates_on_stop() -> None:
    class _StubPlayProc(PlaybackProcess):
        def __init__(self) -> None:
            self._rc: int | None = None
            self.terminated = False

        @property
        def returncode(self) -> int | None:
            return self._rc

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            return self._rc or -15

        def terminate(self) -> None:
            self.terminated = True
            self._rc = -15

    proc = _StubPlayProc()

    class _ProcBackend(FakeAudioBackend):
        def play_proc(
            self,
            path: str,
            volume: float = 1.0,
            raw: bool = True,
        ) -> PlaybackProcess | None:
            return proc

    checks = 0

    def stop_on_second() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    rc, interrupted = _ProcBackend().play_interruptible(
        "/tmp/x.wav",
        should_stop=stop_on_second,
        poll_interval=0.01,
    )
    assert interrupted is True
    assert rc == -15
    assert proc.terminated is True


def test_play_interruptible_skips_spawn_if_already_stopped() -> None:
    spawned = False

    class _CountingBackend(FakeAudioBackend):
        def play_proc(
            self,
            path: str,
            volume: float = 1.0,
            raw: bool = True,
        ) -> PlaybackProcess | None:
            nonlocal spawned
            spawned = True
            return None

    rc, interrupted = _CountingBackend().play_interruptible(
        "/tmp/x.wav",
        should_stop=lambda: True,
    )
    assert (rc, interrupted) == (-15, True)
    assert spawned is False


def test_linux_procs_start_new_session_and_terminate_process_uses_killpg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_kwargs: list[dict[str, object]] = []
    fake_proc = FakeProc(FakeStdout(b""))

    def fake_popen(argv: list[str], **kwargs: object) -> FakeProc:
        seen_kwargs.append(kwargs)
        return fake_proc

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", fake_popen)
        b = LinuxBackend()
        b.capture_proc()
        b.play_proc("/tmp/x.wav")
    assert all(kw.get("start_new_session") is True for kw in seen_kwargs)

    killed: list[tuple[int, int]] = []
    orig_killpg = os.killpg

    def _record_killpg(pid: int, sig: int) -> None:
        killed.append((pid, sig))
        orig_killpg(pid, sig)

    monkeypatch.setattr(os, "killpg", _record_killpg)
    isolated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        start_new_session=True,
    )
    try:
        terminate_process(isolated, timeout=2.0)
        assert killed and killed[-1] == (isolated.pid, signal.SIGTERM)
    finally:
        if isolated.poll() is None:
            isolated.kill()
            isolated.wait(timeout=2)
