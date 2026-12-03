"""Wake-word matching and wake-phrase stripping."""
from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from pudgy.logging import VoiceLogger

# Whisper hears "pudgy" as many phonetic variants on a far-field mic (fudgy,
# budget, pudge). Accept close phonetic matches, but require a wake prefix
# unless allow_bare=True with trailing speech.
WAKE_VERIFY: tuple[str, ...] = (
    "pudgy",
    "pudgie",
    "pudge",
    "pudgi",
    "budgy",
    "budgie",
    "paji",
    "pajee",
    "pajima",
    "pujee",
    "pudguru",
    "pudgee",
    "puddy",
    "puddi",
    "budge",
    "fudgy",
    "fudge",
    "budget",
    "pudg",
    "pooja",
    "puggy",
    "punchy",
    "pungi",
)

WAKE_PREFIX: tuple[str, ...] = ("hey", "hay", "hi", "okay", "ok", "okey", "yo")


def looks_like_wake_name(word: str) -> bool:
    """True when a word is (or sounds enough like) the wake name.

    Shared by is_wake() and strip_wake() so the two can never drift apart.
    """
    if word in WAKE_VERIFY:
        return True
    if len(word) < 4:
        return False
    return any(
        difflib.SequenceMatcher(None, word, target).ratio() >= 0.66
        for target in ("pudgy", "pudge")
    )


def is_wake(text: str, allow_bare: bool = False) -> bool:
    """True when a transcript is addressed to Pudgy.

    Two acceptance paths (Jeremy 2026-12-03, review P0-1):
      * prefix + name, e.g. "hey pudgy", "okay budgie".
      * name only, ONLY when `allow_bare` is set and there is real speech (>= 2
        words) after the name: "Pudgy, remind me..." passes, while bare "Pudgy"
        stays rejected.
    """
    words = re.findall(r"[a-z']+", text.lower())
    has_name = any(looks_like_wake_name(w) for w in words)
    if not has_name:
        return False
    if any(w in WAKE_PREFIX for w in words):
        return True
    if not allow_bare:
        return False
    return len(strip_wake(text).split()) >= 2


def strip_wake(text: str) -> str:
    """Return only the tokens strictly after the wake name (or the whole command if absent)."""
    words = text.split()
    for idx, word in enumerate(words):
        clean = re.sub(r"[^a-z']", "", word.lower())
        if looks_like_wake_name(clean):
            return " ".join(words[idx + 1 :]).strip(" ,.?!")
    return " ".join(words).strip(" ,.?!")


def resolve_wake_onnx_models(
    wake_onnx_path: Path | None,
    wake_dir: Path,
) -> tuple[Path, ...]:
    """Resolve one or more custom wake `.onnx` paths from config or the drop-in folder."""
    if wake_onnx_path is not None:
        if wake_onnx_path.is_dir():
            return tuple(sorted(wake_onnx_path.glob("*.onnx")))
        if wake_onnx_path.is_file():
            return (wake_onnx_path,)
        return ()
    if wake_dir.is_dir():
        return tuple(sorted(wake_dir.glob("*.onnx")))
    return ()


class WakeSpotterProto(Protocol):
    """Optional streaming wake-word spotter interface (e.g. openWakeWord ONNX)."""

    @property
    def ready(self) -> bool: ...

    @property
    def model_names(self) -> tuple[str, ...]: ...

    def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None: ...

    def reset(self) -> None: ...


def _default_openwakeword_factory(model_paths: list[str]) -> object:
    from openwakeword.model import Model

    return Model(wakeword_models=model_paths, inference_framework="onnx")


class OnnxWakeSpotter:
    """Streaming openWakeWord adapter over one or more custom `.onnx` wake models."""

    _FRAME_BYTES: int = 2560  # 1280 s16le samples = 80 ms @ 16 kHz

    def __init__(
        self,
        model_paths: Sequence[Path],
        *,
        threshold: float = 0.5,
        logger: VoiceLogger | None = None,
        model_factory: Callable[[list[str]], object] | None = None,
    ) -> None:
        self._model_paths = tuple(p for p in model_paths if p.is_file())
        self._threshold = threshold
        self._logger = logger
        self._model: object | None = None
        self._pcm_buf = bytearray()
        self._unavailable = len(self._model_paths) == 0

        if not self._unavailable:
            factory = model_factory or _default_openwakeword_factory
            try:
                self._model = factory([str(p) for p in self._model_paths])
            except ImportError:
                self._unavailable = True
                if self._logger is not None:
                    self._logger.log(
                        "wake: custom model(s) found but 'openwakeword' is not installed; "
                        "falling back to Whisper wake"
                    )
            except Exception as exc:
                self._unavailable = True
                if self._logger is not None:
                    self._logger.log(
                        f"wake: failed to load custom wake model(s) ({exc}); "
                        "falling back to Whisper wake"
                    )

    @property
    def ready(self) -> bool:
        return (not self._unavailable) and (self._model is not None)

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(p.stem for p in self._model_paths)

    def reset(self) -> None:
        self._pcm_buf.clear()
        if self._model is not None:
            reset_fn = getattr(self._model, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None:
        """Consume raw s16le 16 kHz PCM and return `(model_name, score)` on wake hit."""
        if not self.ready or not pcm_s16le:
            return None
        predict_fn = getattr(self._model, "predict", None)
        if not callable(predict_fn):
            self._unavailable = True
            return None

        self._pcm_buf.extend(pcm_s16le)
        best_hit: tuple[str, float] | None = None
        try:
            while len(self._pcm_buf) >= self._FRAME_BYTES:
                frame = bytes(self._pcm_buf[: self._FRAME_BYTES])
                del self._pcm_buf[: self._FRAME_BYTES]
                samples = np.frombuffer(frame, dtype=np.int16)
                scores = predict_fn(samples)
                if not isinstance(scores, Mapping):
                    continue
                for name, raw_score in scores.items():
                    score = float(raw_score)
                    if score >= self._threshold and (
                        best_hit is None or score > best_hit[1]
                    ):
                        best_hit = (str(name), score)
        except Exception as exc:
            self._unavailable = True
            self._pcm_buf.clear()
            if self._logger is not None:
                self._logger.log(
                    f"wake: custom wake model error ({exc}); falling back to Whisper wake"
                )
            return None
        return best_hit
