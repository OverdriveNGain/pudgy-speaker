"""Typed faster-whisper transcription wrapper."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol

import numpy as np

from pudgy.config import Settings


class WhisperSegmentProto(Protocol):
    """Minimal segment surface returned by faster-whisper."""

    @property
    def text(self) -> str: ...


class WhisperModelProto(Protocol):
    """Minimal faster-whisper WhisperModel surface (fixes P2-6)."""

    def transcribe(
        self,
        audio: object,
        *,
        language: str = ...,
        beam_size: int = ...,
        vad_filter: bool = ...,
    ) -> tuple[Iterable[WhisperSegmentProto], object]: ...


class Transcriber(Protocol):
    """Speech-to-text interface used by capture and the main loop."""

    def warm(self) -> None: ...

    def transcribe(self, raw: bytes, *, fast: bool = False) -> str: ...


def _default_model_factory(name: str) -> WhisperModelProto:
    from faster_whisper import WhisperModel

    model: WhisperModelProto = WhisperModel(name, device="cpu", compute_type="int8")
    return model


class WhisperTranscriber:
    """Cached local faster-whisper transcriber (int8 CPU)."""

    def __init__(
        self,
        settings: Settings,
        *,
        model_factory: Callable[[str], WhisperModelProto] | None = None,
    ) -> None:
        self._settings = settings
        self._model_factory = model_factory or _default_model_factory
        self._models: dict[str, WhisperModelProto] = {}

    def _get_model(self, name: str) -> WhisperModelProto:
        if name not in self._models:
            self._models[name] = self._model_factory(name)
        return self._models[name]

    def warm(self) -> None:
        """Warm both wake (`tiny.en`) and command (`base.en`) models up front."""
        for name in (self._settings.wake_model_name, self._settings.cmd_model_name):
            self._get_model(name)

    def transcribe(self, raw: bytes, *, fast: bool = False) -> str:
        """Transcribe raw s16le mono audio; `fast=True` skips VAD for low wake latency."""
        if len(raw) < int(self._settings.rate * 2 * 0.3):
            return ""
        usable = len(raw) - (len(raw) % 2)
        pcm = np.frombuffer(raw[:usable], dtype=np.int16)
        audio = pcm.astype(np.float32) / 32768.0
        if fast:
            model = self._get_model(self._settings.wake_model_name)
            segs, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=False)
        else:
            model = self._get_model(self._settings.cmd_model_name)
            segs, _ = model.transcribe(
                audio,
                language="en",
                beam_size=self._settings.cmd_beam_size,
                vad_filter=self._settings.cmd_vad_filter,
            )
        return " ".join(s.text for s in segs).strip()
