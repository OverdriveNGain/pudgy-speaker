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
