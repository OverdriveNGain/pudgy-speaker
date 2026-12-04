"""Tests for typed WhisperTranscriber wrapper."""
from __future__ import annotations

from dataclasses import dataclass, replace

from pudgy.config import Settings
from pudgy.transcribe import WhisperModelProto, WhisperTranscriber
from tests.conftest import tone_bytes


@dataclass(frozen=True)
class _FakeSeg:
    text: str


class _FakeWhisperModel:
    def __init__(self, name: str, transcript: str) -> None:
        self.name = name
        self.transcript = transcript
        self.calls: list[dict[str, object]] = []

    def transcribe(
        self,
        audio: object,
        *,
        language: str = "en",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> tuple[list[_FakeSeg], object]:
        self.calls.append(
            {
                "audio": audio,
                "language": language,
                "beam_size": beam_size,
                "vad_filter": vad_filter,
            }
        )
        return ([_FakeSeg(self.transcript)], object())


class TestWhisperTranscriber:
    def test_short_clip_returns_empty_without_loading_model(
        self,
        tmp_settings: Settings,
    ) -> None:
        created: list[str] = []

        def factory(name: str) -> WhisperModelProto:
            created.append(name)
            return _FakeWhisperModel(name, "unused")

        tr = WhisperTranscriber(tmp_settings, model_factory=factory)
        assert tr.transcribe(b"\x00\x00" * 100) == ""
        assert created == []

    def test_fast_vs_accurate_decode_and_model_caching(
        self,
        tmp_settings: Settings,
    ) -> None:
        models: dict[str, _FakeWhisperModel] = {}

        def factory(name: str) -> WhisperModelProto:
            m = _FakeWhisperModel(name, f"from:{name}")
            models[name] = m
            return m

        tr = WhisperTranscriber(tmp_settings, model_factory=factory)
        raw = tone_bytes(0.5) + b"\x01"  # odd trailing byte safely dropped

        assert tr.transcribe(raw, fast=True) == f"from:{tmp_settings.wake_model_name}"
        assert tr.transcribe(raw, fast=True) == f"from:{tmp_settings.wake_model_name}"
        assert tr.transcribe(raw, fast=False) == f"from:{tmp_settings.cmd_model_name}"

        wake_model = models[tmp_settings.wake_model_name]
        cmd_model = models[tmp_settings.cmd_model_name]
        assert len(wake_model.calls) == 2
        assert wake_model.calls[0]["beam_size"] == 1
        assert wake_model.calls[0]["vad_filter"] is False
        assert cmd_model.calls[0]["beam_size"] == 1
        assert cmd_model.calls[0]["vad_filter"] is False

    def test_custom_cmd_beam_size_and_vad_filter_override(
        self,
        tmp_settings: Settings,
    ) -> None:
        models: dict[str, _FakeWhisperModel] = {}

        def factory(name: str) -> WhisperModelProto:
            m = _FakeWhisperModel(name, "hi")
            models[name] = m
            return m

        custom = replace(tmp_settings, cmd_beam_size=5, cmd_vad_filter=True)
        tr = WhisperTranscriber(custom, model_factory=factory)
        assert tr.transcribe(tone_bytes(0.5), fast=False) == "hi"
        cmd_call = models[custom.cmd_model_name].calls[0]
        assert cmd_call["beam_size"] == 5
        assert cmd_call["vad_filter"] is True

    def test_warm_loads_both_models(self, tmp_settings: Settings) -> None:
        loaded: list[str] = []

        def factory(name: str) -> WhisperModelProto:
            loaded.append(name)
            return _FakeWhisperModel(name, "")

        tr = WhisperTranscriber(tmp_settings, model_factory=factory)
        tr.warm()
        assert loaded == [tmp_settings.wake_model_name, tmp_settings.cmd_model_name]
