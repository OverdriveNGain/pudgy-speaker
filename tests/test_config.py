"""Tests for TOML and PUDGY_* environment overrides on Settings."""
from __future__ import annotations

from pathlib import Path

import pytest

from pudgy.config import Settings


class TestSettingsOverrides:
    def test_toml_and_env_precedence(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        toml_path = tmp_path / "pudgy.toml"
        toml_path.write_text(
            '[audio]\n'
            'card = "auto" # comment\n'
            'level_mode = "rms"\n'
            "min_voice_chunks = 2\n"
            "barge_in = true\n"
            "confirm_destructive = false\n"
            'translate_cmd = "tr-cli {text}"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("PUDGY_CARD", "hw:3,0")
        monkeypatch.setenv("PUDGY_BARGE_IN", "false")

        s = Settings.from_env(tmp_path)
        # Env wins over TOML.
        assert s.card == "hw:3,0"
        assert s.barge_in is False
        # TOML wins over defaults.
        assert s.level_mode == "rms"
        assert s.min_voice_chunks == 2
        assert s.confirm_destructive is False
        assert s.translate_cmd == "tr-cli {text}"

        # Explicit CLI kwargs win over both env and TOML.
        s_cli = Settings.from_env(tmp_path, barge_in=True, confirm_destructive=True)
        assert s_cli.barge_in is True
        assert s_cli.confirm_destructive is True

    def test_missing_or_invalid_toml_falls_back_to_defaults(self, tmp_path: Path) -> None:
        s = Settings.from_env(tmp_path, config_path=tmp_path / "nonexistent.toml")
        assert s.card == "hw:1,0"
        assert s.level_mode == "peak"
        assert s.min_voice_chunks == 1

    def test_empty_env_var_falls_back_to_toml_or_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        (tmp_path / "pudgy.toml").write_text('card = "hw:2,0"\n', encoding="utf-8")
        monkeypatch.setenv("PUDGY_CARD", "")
        s = Settings.from_env(tmp_path)
        assert s.card == "hw:2,0"

        monkeypatch.setenv("PUDGY_LEVEL_MODE", "")
        assert Settings.from_env(tmp_path).level_mode == "peak"

    def test_vad_and_wake_threshold_defaults_and_overrides(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        defaults = Settings.from_env(tmp_path)
        assert defaults.vad_enabled is True
        assert defaults.vad_threshold == 0.5
        assert defaults.wake_threshold == 0.8
        assert defaults.wake_active is None
        assert defaults.audio_keepalive is True
        assert defaults.keepalive_dither == 1
        assert defaults.turn_enabled is True
        assert defaults.turn_threshold == 0.5
        assert defaults.turn_pause_check == 0.55
        assert defaults.turn_model_path is None
        assert defaults.jev_enabled is True
        assert defaults.jev_threshold == 0.5
        assert defaults.typesafe_api_key is None
        assert defaults.openrouter_api_key is None
        assert defaults.wake_dir == tmp_path / "state" / "voice" / "wake"
        assert defaults.models_wake_dir == tmp_path / "models" / "wake"
        assert defaults.wake_features_dir == tmp_path / "models" / "wake" / "features"
        assert defaults.turn_dir == tmp_path / "state" / "voice" / "turn"
        assert defaults.models_turn_dir == tmp_path / "models" / "turn"

        (tmp_path / "pudgy.toml").write_text(
            "vad_enabled = false\nvad_threshold = 0.65\nwake_threshold = 0.72\n"
            'wake_active = "pudgy_hey_okay.onnx"\n'
            "audio_keepalive = false\nkeepalive_dither = 999\n"
            "turn_enabled = false\nturn_threshold = 0.62\nturn_pause_check = 0.45\n",
            encoding="utf-8",
        )
        from_toml = Settings.from_env(tmp_path)
        assert from_toml.vad_enabled is False
        assert from_toml.vad_threshold == 0.65
        assert from_toml.wake_threshold == 0.72
        assert from_toml.wake_active == "pudgy_hey_okay.onnx"
        assert from_toml.audio_keepalive is False
        assert from_toml.keepalive_dither == 64
        assert from_toml.turn_enabled is False
        assert from_toml.turn_threshold == 0.62
        assert from_toml.turn_pause_check == 0.45

        monkeypatch.setenv("PUDGY_VAD_ENABLED", "true")
        monkeypatch.setenv("PUDGY_VAD_THRESHOLD", "0.4")
        monkeypatch.setenv("PUDGY_WAKE_THRESHOLD", "0.8")
        monkeypatch.setenv("PUDGY_WAKE_ACTIVE", "pudgy_hey_okay_hello")
        monkeypatch.setenv("PUDGY_AUDIO_KEEPALIVE", "true")
        monkeypatch.setenv("PUDGY_KEEPALIVE_DITHER", "0")
        monkeypatch.setenv("PUDGY_TURN_ENABLED", "true")
        monkeypatch.setenv("PUDGY_TURN_THRESHOLD", "0.75")
        monkeypatch.setenv("PUDGY_TURN_PAUSE_CHECK", "0.60")
        monkeypatch.setenv("PUDGY_CMD_BEAM_SIZE", "3")
        monkeypatch.setenv("PUDGY_CMD_VAD_FILTER", "true")
        monkeypatch.setenv("PUDGY_PIPER_WARM", "false")
        monkeypatch.setenv("PUDGY_ACK_OVERLAP_STT", "false")
        monkeypatch.setenv("PUDGY_TURN_MODEL", str(tmp_path / "custom-turn.onnx"))
        monkeypatch.setenv("PUDGY_JEV_ENABLED", "true")
        monkeypatch.setenv("PUDGY_JEV_MODEL", "jev-1.14.0")
        monkeypatch.setenv("PUDGY_JEV_THRESHOLD", "0.65")
        monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
        from_env = Settings.from_env(tmp_path)
        assert from_env.vad_enabled is True
        assert from_env.vad_threshold == 0.4
        assert from_env.wake_threshold == 0.8
        assert from_env.wake_active == "pudgy_hey_okay_hello"
        assert from_env.audio_keepalive is True
        assert from_env.keepalive_dither == 0
        assert from_env.turn_enabled is True
        assert from_env.turn_threshold == 0.75
        assert from_env.turn_pause_check == 0.60
        assert from_env.cmd_beam_size == 3
        assert from_env.cmd_vad_filter is True
        assert from_env.piper_warm is False
        assert from_env.ack_overlap_stt is False
        assert from_env.turn_model_path == (tmp_path / "custom-turn.onnx").resolve()
        assert from_env.jev_enabled is True
        assert from_env.jev_model == "jev-1.14.0"
        assert from_env.jev_threshold == 0.65
        assert from_env.typesafe_api_key == "ts-test-key"
        assert from_env.openrouter_api_key == "or-test-key"

        from_cli = Settings.from_env(tmp_path, wake_active="all")
        assert from_cli.wake_active == "all"
