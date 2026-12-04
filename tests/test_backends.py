"""Tests for Linux ALSA and macOS AVFoundation audio backends."""
from __future__ import annotations

import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path

import pytest

from pudgy.backends import (
    DEFAULT_CARD,
    DEFAULT_DARWIN_DEVICE,
    PLAYBACK_CHUNK_BYTES,
    BackendError,
    DarwinBackend,
    LinuxBackend,
    PlaybackProcess,
    _DarwinAudioKeepalive,
    _PersistentAlsaPlayback,
    _wav_is_48k_stereo,
    decode_pcm_48k_stereo,
    get_backend,
    make_keepalive_pcm,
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


class TestPersistentKeepalivePlayback:
    def test_make_keepalive_pcm_and_decode_fast_and_ffmpeg_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        zeros = make_keepalive_pcm(10, channels=2, dither_lsb=0)
        assert zeros == b"\x00" * (10 * 2 * 2)

        dither = make_keepalive_pcm(200, channels=2, dither_lsb=2)
        samples = struct.unpack(f"<{200 * 2}h", dither)
        assert all(-2 <= s <= 2 for s in samples)
        assert any(s != 0 for s in samples)

        # 48 kHz stereo WAV uses wave.open fast path (ffmpeg must not be invoked).
        wav48 = tmp_path / "stereo48.wav"
        frame_bytes = struct.pack("<hh", 1000, -1000) * 8
        with wave.open(str(wav48), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(frame_bytes)

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: pytest.fail("ffmpeg should not run on 48k stereo WAV"),
        )
        raw = decode_pcm_48k_stereo(str(wav48), volume=1.0)
        assert raw == frame_bytes
        scaled = decode_pcm_48k_stereo(str(wav48), volume=0.5)
        assert scaled is not None
        assert struct.unpack("<2h", scaled[:4]) == (500, -500)

        # Non-48k non-WAV / invalid WAV input delegates to ffmpeg.
        seen_argv: list[list[str]] = []

        def fake_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
            seen_argv.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout=b"\x01\x00\x02\x00", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        mono = tmp_path / "mono16.wav"
        mono.write_bytes(b"RIFF")
        assert decode_pcm_48k_stereo(str(mono), volume=0.75) == b"\x01\x00\x02\x00"
        assert seen_argv and "-af" in seen_argv[0] and "volume=0.75" in seen_argv[0]

    def test_decode_pcm_48k_stereo_resamples_piper_22k_mono_in_memory(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        piper_wav = tmp_path / "piper_22k.wav"
        n_in = 2205  # 0.1s at 22050 Hz
        frames_in = struct.pack("<h", 1000) * n_in
        with wave.open(str(piper_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(frames_in)

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: pytest.fail("ffmpeg should not run on 16-bit PCM WAV"),
        )
        pcm = decode_pcm_48k_stereo(str(piper_wav), volume=0.5)
        assert pcm is not None
        expected_frames = round(n_in * 48000 / 22050)
        assert len(pcm) == expected_frames * 4  # 16-bit stereo
        assert struct.unpack("<2h", pcm[:4]) == (500, 500)
        assert struct.unpack("<2h", pcm[-4:]) == (500, 500)

    def test_linux_keepalive_argv_and_persistent_sink_streams_and_interrupts(self) -> None:
        assert LinuxBackend("hw:1,0").keepalive_argv() == [
            "sg",
            "audio",
            "-c",
            "aplay -q -D hw:1,0 -f S16_LE -r 48000 -c 2 -t raw "
            "--buffer-time=60000 --period-time=20000",
        ]

        class _FakeStdin:
            def __init__(self) -> None:
                self.chunks: list[bytes] = []
                self.closed = False
                self.first_write = threading.Event()

            def write(self, data: bytes) -> int:
                self.chunks.append(data)
                self.first_write.set()
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self.closed = True

        class _FakeSinkProc:
            def __init__(self) -> None:
                self.stdin = _FakeStdin()
                self._rc: int | None = None
                self.terminated = False

            def poll(self) -> int | None:
                return self._rc

            def wait(self, timeout: float | None = None) -> int:
                return self._rc or 0

            def terminate(self) -> None:
                self.terminated = True
                self._rc = -15

        proc = _FakeSinkProc()
        clip_bytes = struct.pack("<hh", 1234, -1234) * (PLAYBACK_CHUNK_BYTES // 4 + 20)
        sink = _PersistentAlsaPlayback(
            "hw:1,0",
            dither_lsb=1,
            popen=lambda *a, **k: proc,
            decoder=lambda _p, _v: clip_bytes,
            pace_seconds=0.002,
        )
        assert sink.start() is True
        try:
            assert proc.stdin.first_write.wait(timeout=1.0)
            rc, interrupted = sink.play_file("/tmp/chime.wav") or (-99, True)
            assert (rc, interrupted) == (0, False)
            joined = b"".join(proc.stdin.chunks)
            assert clip_bytes[:PLAYBACK_CHUNK_BYTES] in joined

            # Interruptible playback stops early and keeps the persistent sink alive.
            slow_clip = struct.pack("<hh", 777, 777) * (PLAYBACK_CHUNK_BYTES * 20)
            sink._decoder = lambda _p, _v: slow_clip
            checks = 0

            def _stop_soon() -> bool:
                nonlocal checks
                checks += 1
                return checks >= 2

            rc_int, interrupted_int = sink.play_file(
                "/tmp/long.wav",
                should_stop=_stop_soon,
                poll_interval=0.005,
            ) or (-99, False)
            assert (rc_int, interrupted_int) == (-15, True)
            assert sink.alive is True
        finally:
            sink.close()
        assert proc.terminated is True
        assert proc.stdin.closed is True

    def test_linux_backend_routes_play_through_open_sink_and_falls_back_after_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        play_calls: list[tuple[str, float, bool]] = []

        class _StubSink:
            def __init__(self) -> None:
                self.alive = True
                self.closed = False

            def start(self) -> bool:
                return True

            def play_file(
                self,
                path: str,
                *,
                volume: float = 1.0,
                should_stop: object = None,
                poll_interval: float = 0.05,
                timeout: float = 120.0,
            ) -> tuple[int, bool]:
                play_calls.append((path, volume, should_stop is not None))
                return (0, False)

            def close(self) -> None:
                self.alive = False
                self.closed = True

        stub = _StubSink()
        backend = LinuxBackend("hw:1,0")
        monkeypatch.setattr("pudgy.backends._PersistentAlsaPlayback", lambda *a, **k: stub)
        assert backend.open_playback(dither_lsb=1) is True
        assert backend.play("/tmp/up.wav", volume=0.6, raw=False) == 0
        assert backend.play_interruptible("/tmp/say.wav", should_stop=lambda: False) == (0, False)
        assert play_calls == [("/tmp/up.wav", 0.6, False), ("/tmp/say.wav", 1.0, True)]

        backend.close_playback()
        assert stub.closed is True

        seen_fallback: list[list[str]] = []

        def fake_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
            seen_fallback.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        assert backend.play("/tmp/after.wav", volume=0.5, raw=False) == 0
        assert seen_fallback == [backend.play_argv("/tmp/after.wav", 0.5, False)]

    def test_darwin_audio_keepalive_creates_and_cleans_up_wav_and_afplay(self) -> None:
        spawned: list[list[str]] = []
        started = threading.Event()

        class _FakeAfplayProc:
            def __init__(self) -> None:
                self._rc: int | None = None
                self.terminated = False

            @property
            def returncode(self) -> int | None:
                return self._rc

            def poll(self) -> int | None:
                return self._rc

            def wait(self, timeout: float | None = None) -> int:
                return self._rc or 0

            def terminate(self) -> None:
                self.terminated = True
                self._rc = -15

        proc = _FakeAfplayProc()

        def fake_popen(argv: list[str], **_kw: object) -> PlaybackProcess:
            spawned.append(argv)
            started.set()
            return proc

        ka = _DarwinAudioKeepalive(
            dither_lsb=1,
            wav_seconds=0.1,
            poll_interval=0.01,
            popen=fake_popen,
        )
        assert ka.start() is True
        wav_path = ka.wav_path
        assert wav_path is not None and wav_path.is_file()
        assert started.wait(timeout=1.0)
        assert spawned[0] == ["afplay", str(wav_path)]
        ka.close()
        assert proc.terminated is True
        assert not wav_path.exists()
