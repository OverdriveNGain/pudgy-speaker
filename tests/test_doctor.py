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

    def test_darwin_missing_piper_is_warn_when_say_present_else_fail(
        self, tmp_settings: Settings
    ) -> None:
        settings = replace(tmp_settings, mock_agent=True)
        results_warn = run_doctor(
            settings,
            DarwinBackend(),
            which=lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "afplay", "say") else None,
            module_exists=lambda _: True,
        )
        report, rc = format_doctor_report(results_warn)
        assert rc == 0
        assert "[WARN] tts:piper" in report
        assert "macOS say fallback available" in report

        results_fail = run_doctor(
            settings,
            DarwinBackend(),
            which=lambda name: f"/usr/bin/{name}" if name in ("ffmpeg", "afplay") else None,
            module_exists=lambda _: True,
        )
        report_fail, rc_fail = format_doctor_report(results_fail)
        assert rc_fail == 1
        assert "[FAIL] tts:piper" in report_fail

    def test_doctor_reports_malformed_agent_template_vad_and_translate(
        self, tmp_settings: Settings
    ) -> None:
        vad_path = tmp_settings.repo_dir / "silero.onnx"
        vad_path.write_bytes(b"vad")
        settings = replace(
            tmp_settings,
            agent_cmd_template='openclaw --msg "unclosed',
            vad_enabled=True,
            vad_model_path=vad_path,
            translate_cmd="tr-bin {text}",
        )
        results = run_doctor(
            settings,
            FakeAudioBackend(),
            which=lambda name: None if name == "tr-bin" else f"/usr/bin/{name}",
            module_exists=lambda m: m != "onnxruntime",
        )
        report, rc = format_doctor_report(results)
        assert rc == 1
        assert "[FAIL] agent" in report
        assert "[FAIL] vad:silero" in report
        assert "[FAIL] tts:translate" in report

    def test_doctor_checks_bundled_vad_and_wake_onnx_drop_in(
        self, tmp_settings: Settings
    ) -> None:
        wake_file = tmp_settings.models_wake_dir / "hey_pudgy.onnx"
        wake_file.parent.mkdir(parents=True, exist_ok=True)
        wake_file.write_bytes(b"onnx")

        settings_on = replace(tmp_settings, mock_agent=True, vad_enabled=True)
        res_missing_feats = run_doctor(
            settings_on,
            FakeAudioBackend(),
            which=lambda name: f"/usr/bin/{name}",
            module_exists=lambda _: True,
        )
        rep_missing, rc_missing = format_doctor_report(res_missing_feats)
        assert rc_missing == 1
        assert "[OK]   vad:silero" in rep_missing
        assert "(bundled)" in rep_missing
        assert "[FAIL] wake:onnx" in rep_missing
        assert "feature extractors missing" in rep_missing

        settings_on.wake_features_dir.mkdir(parents=True, exist_ok=True)
        (settings_on.wake_features_dir / "melspectrogram.onnx").write_bytes(b"m")
        (settings_on.wake_features_dir / "embedding_model.onnx").write_bytes(b"e")

        res_ok = run_doctor(
            settings_on,
            DarwinBackend(),
            which=lambda name: f"/usr/bin/{name}",
            module_exists=lambda _: True,
        )
        rep_ok, rc_ok = format_doctor_report(res_ok)
        assert rc_ok == 0
        assert "[OK]   wake:onnx" in rep_ok
        assert "hey_pudgy.onnx" in rep_ok

        bad_wake = replace(
            tmp_settings,
            mock_agent=True,
            wake_onnx_path=tmp_settings.repo_dir / "missing.onnx",
        )
        res_fail = run_doctor(
            bad_wake,
            FakeAudioBackend(),
            which=lambda name: f"/usr/bin/{name}",
            module_exists=lambda _: True,
        )
        rep_fail, rc_fail = format_doctor_report(res_fail)
        assert rc_fail == 1
        assert "[FAIL] wake:onnx" in rep_fail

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

    def test_doctor_reports_registered_wake_words_and_missing_active_model(
        self,
        tmp_settings: Settings,
    ) -> None:
        tmp_settings.models_wake_dir.mkdir(parents=True, exist_ok=True)
        (tmp_settings.models_wake_dir / "m1.onnx").write_bytes(b"1")
        (tmp_settings.models_wake_dir / "m2.onnx").write_bytes(b"2")
        (tmp_settings.models_wake_dir / "models.json").write_text(
            '{"active": "m1.onnx", "models": {"m1.onnx": {"wake_words": ["hey pudgy"]}, '
            '"m2.onnx": {"wake_words": ["okay pudgy"]}}}',
            encoding="utf-8",
        )
        tmp_settings.wake_features_dir.mkdir(parents=True, exist_ok=True)
        (tmp_settings.wake_features_dir / "melspectrogram.onnx").write_bytes(b"m")
        (tmp_settings.wake_features_dir / "embedding_model.onnx").write_bytes(b"e")

        s_ok = replace(tmp_settings, mock_agent=True)
        rep_ok, rc_ok = format_doctor_report(
            run_doctor(
                s_ok,
                DarwinBackend(),
                which=lambda name: f"/usr/bin/{name}",
                module_exists=lambda _: True,
            )
        )
        assert rc_ok == 0
        assert "m1.onnx (hey pudgy) [2 registered]" in rep_ok

        s_missing = replace(tmp_settings, mock_agent=True, wake_active="nonexistent")
        rep_fail, rc_fail = format_doctor_report(
            run_doctor(
                s_missing,
                DarwinBackend(),
                which=lambda name: f"/usr/bin/{name}",
                module_exists=lambda _: True,
            )
        )
        assert rc_fail == 1
        assert "active model not found: nonexistent" in rep_fail

    def test_doctor_checks_smart_turn_model_status(self, tmp_settings: Settings) -> None:
        s_off = replace(tmp_settings, mock_agent=True, turn_enabled=False)
        rep_off, _ = format_doctor_report(
            run_doctor(
                s_off,
                DarwinBackend(),
                which=lambda name: f"/usr/bin/{name}",
                module_exists=lambda _: True,
            )
        )
        assert "[OK]   turn:smart-turn" in rep_off
        assert "disabled" in rep_off

        turn_file = tmp_settings.models_turn_dir / "smart-turn.onnx"
        turn_file.parent.mkdir(parents=True, exist_ok=True)
        turn_file.write_bytes(b"onnx")
        s_on = replace(tmp_settings, mock_agent=True, turn_enabled=True)
        rep_on, _ = format_doctor_report(
            run_doctor(
                s_on,
                DarwinBackend(),
                which=lambda name: f"/usr/bin/{name}",
                module_exists=lambda _: True,
            )
        )
        assert "[OK]   turn:smart-turn" in rep_on
        assert "smart-turn.onnx" in rep_on

        s_bad = replace(
            tmp_settings,
            mock_agent=True,
            turn_enabled=True,
            turn_model_path=tmp_settings.repo_dir / "missing-turn.onnx",
        )
        rep_bad, rc_bad = format_doctor_report(
            run_doctor(
                s_bad,
                DarwinBackend(),
                which=lambda name: f"/usr/bin/{name}",
                module_exists=lambda _: True,
            )
        )
        assert rc_bad == 1
        assert "[FAIL] turn:smart-turn" in rep_bad

    def test_doctor_reports_jev_provider_without_leaking_keys(
        self, tmp_settings: Settings
    ) -> None:
        for cfg, expected in (
            (
                replace(tmp_settings, mock_agent=False, typesafe_api_key="super-secret-ts"),
                "typesafe",
            ),
            (
                replace(tmp_settings, mock_agent=False, openrouter_api_key="super-secret-or"),
                "openrouter",
            ),
            (replace(tmp_settings, mock_agent=False, jev_enabled=False), "disabled"),
            (replace(tmp_settings, mock_agent=False), "local rules"),
        ):
            rep, _ = format_doctor_report(
                run_doctor(
                    cfg,
                    DarwinBackend(),
                    which=lambda name: f"/usr/bin/{name}",
                    module_exists=lambda _: True,
                )
            )
            assert "[OK]   followup:jev" in rep
            assert expected in rep
            assert "super-secret" not in rep
