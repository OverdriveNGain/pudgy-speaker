"""Tests for `pudgy.doctor` preflight checks."""
from __future__ import annotations

import wave
from dataclasses import replace

from pudgy.backends import BackendError, DarwinBackend, LinuxBackend
from pudgy.config import Settings
from pudgy.doctor import format_doctor_report, run_doctor
from tests.conftest import FakeAudioBackend


def _touch_chimes(settings: Settings) -> None:
    for p in (settings.chime_up_path, settings.chime_down_path, settings.chime_ack_path):
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x00\x00\x00\x00")


class TestDoctor:
    def test_all_ok_returns_zero(self, tmp_settings: Settings) -> None:
        fake_bin = tmp_settings.repo_dir / "bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        piper = fake_bin / "piper"
        piper.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")
        _touch_chimes(tmp_settings)

        results = run_doctor(
            tmp_settings,
            FakeAudioBackend(),
            which=lambda name: str(piper) if name == "piper" else f"/usr/bin/{name}",
            module_exists=lambda _: True,
        )
        report, rc = format_doctor_report(results)
        assert rc == 0
        assert "[FAIL]" not in report
        assert "3/3 cached" in report

    def test_darwin_missing_piper_is_warn_not_fail(self, tmp_settings: Settings) -> None:
        settings = replace(tmp_settings, mock_agent=True)
        results = run_doctor(
            settings,
            DarwinBackend(),
            which=lambda name: "/opt/homebrew/bin/ffmpeg" if name == "ffmpeg" else None,
            module_exists=lambda _: True,
        )
        report, rc = format_doctor_report(results)
        assert rc == 0
        assert "[WARN] tts:piper" in report

    def test_linux_missing_sg_and_missing_pkg_returns_one(self, tmp_settings: Settings) -> None:
        class _FailBackend(LinuxBackend):
            def check(self) -> None:
                raise BackendError("sg missing (util-linux)")

            def list_devices(self) -> list[str]:
                return []

        results = run_doctor(
            tmp_settings,
            _FailBackend(),
            which=lambda _: None,
            module_exists=lambda m: m != "faster_whisper",
        )
        report, rc = format_doctor_report(results)
        assert rc == 1
        assert "[FAIL] pkg:faster_whisper" in report
        assert "[FAIL] backend" in report
