"""Tests for cached ffmpeg chime rendering, crash guards, and playback."""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

from pudgy.chime import ChimeManager
from pudgy.config import ChimeDirection, Settings
from pudgy.logging import VoiceLogger
from tests.conftest import FakeAudioBackend


def _write_chime_wav(path: Path, *, rate: int = 48000, channels: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00\x00\x00" * 10)


class TestChimeManager:
    def test_ensure_renders_when_missing_and_caches(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        rendered: list[list[str]] = []

        def fake_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            assert "shell" not in kwargs
            assert kwargs.get("timeout") == 60
            rendered.append(argv)
            _write_chime_wav(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        backend = FakeAudioBackend()
        mgr = ChimeManager(tmp_settings, backend, logger, runner=fake_runner)

        first = mgr.ensure("up")
        assert first == tmp_settings.chime_up_path
        assert len(rendered) == 1
        assert tmp_settings.chime_up_path.with_name("chime-up.wav.version").read_text(
            encoding="utf-8"
        ).strip() == tmp_settings.chime_ver

        # Second call hits cache without running ffmpeg.
        assert mgr.ensure("up") == first
        assert len(rendered) == 1

    def test_re_renders_when_version_matches_but_wav_missing_or_corrupt(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        renders = 0

        def fake_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            nonlocal renders
            renders += 1
            _write_chime_wav(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        mgr = ChimeManager(tmp_settings, FakeAudioBackend(), logger, runner=fake_runner)
        ver_file = tmp_settings.chime_down_path.with_name("chime-down.wav.version")
        ver_file.parent.mkdir(parents=True, exist_ok=True)
        ver_file.write_text(tmp_settings.chime_ver + "\n", encoding="utf-8")

        # Missing wav with matching version triggers render.
        assert mgr.ensure("down") == tmp_settings.chime_down_path
        assert renders == 1

        # Wrong format / truncated wav with matching version triggers re-render.
        _write_chime_wav(tmp_settings.chime_down_path, rate=16000, channels=1)
        assert mgr.ensure("down") == tmp_settings.chime_down_path
        assert renders == 2

    def test_render_failure_never_crashes_loop(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        def failing_runner(argv: list[str], **kwargs: object) -> object:
            raise subprocess.CalledProcessError(1, argv)

        backend = FakeAudioBackend()
        mgr = ChimeManager(tmp_settings, backend, logger, runner=failing_runner)

        assert mgr.ensure("ack") is None
        assert mgr.play("ack") == -1
        assert backend.play_calls == []
        assert any("render failed" in msg for _, msg in logger.recent_entries())

    def test_play_uses_chime_volume_and_non_raw(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            _write_chime_wav(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        backend = FakeAudioBackend(rc=0)
        mgr = ChimeManager(tmp_settings, backend, logger, runner=ok_runner)
        assert mgr.play("up") == 0
        assert backend.play_calls == [
            (str(tmp_settings.chime_up_path), tmp_settings.chime_volume, False)
        ]

    def test_regenerate_and_play_all_unlinks_and_plays_down_up_and_ack(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        for d in ("down", "up", "ack"):
            direction: ChimeDirection = d
            if direction == "down":
                p = tmp_settings.chime_down_path
            elif direction == "up":
                p = tmp_settings.chime_up_path
            else:
                p = tmp_settings.chime_ack_path
            _write_chime_wav(p)

        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            _write_chime_wav(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        backend = FakeAudioBackend(rc=0)
        mgr = ChimeManager(tmp_settings, backend, logger, runner=ok_runner)
        pauses: list[float] = []
        assert mgr.regenerate_and_play_all(pause=pauses.append) == 0
        assert [c[0] for c in backend.play_calls] == [
            str(tmp_settings.chime_down_path),
            str(tmp_settings.chime_up_path),
            str(tmp_settings.chime_ack_path),
        ]
        assert pauses == [0.4, 0.4, 0.4]

    def test_up_chime_is_single_tone_and_ack_is_crisp_double_pip(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        mgr = ChimeManager(tmp_settings, FakeAudioBackend(), logger)
        up_argv = mgr.build_ffmpeg_argv("up", tmp_settings.chime_up_path)
        ack_argv = mgr.build_ffmpeg_argv("ack", tmp_settings.chime_ack_path)
        assert "adelay" not in " ".join(up_argv)
        assert "adelay" in " ".join(ack_argv)
        assert ack_argv[ack_argv.index("-t") + 1] == "0.32"
