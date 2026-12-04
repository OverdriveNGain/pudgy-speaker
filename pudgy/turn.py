"""Smart Turn v3.2 pure-ONNX end-of-turn (prosody & intonation) detector."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from pudgy.logging import VoiceLogger

TURN_SECONDS: int = 8
TURN_RATE: int = 16000
TURN_SAMPLES: int = TURN_SECONDS * TURN_RATE
TURN_N_MELS: int = 80
TURN_FRAMES: int = 800


class TurnDetectorProto(Protocol):
    """End-of-turn acoustic classifier returning turn-complete probability `[0..1]`."""

    @property
    def ready(self) -> bool: ...

    def predict_end_of_turn(self, pcm_s16le: bytes) -> float | None: ...


class _TurnFeatureExtractorProto(Protocol):
    def __call__(
        self,
        waveform: npt.NDArray[np.float32],
        padding: int = ...,
        chunk_length: int | None = ...,
    ) -> npt.NDArray[np.float32]: ...


class _OnnxInputInfoProto(Protocol):
    @property
    def name(self) -> str: ...


class _OnnxSessionProto(Protocol):
    def get_inputs(self) -> list[_OnnxInputInfoProto]: ...

    def run(
        self,
        output_names: object,
        input_feed: dict[str, npt.NDArray[np.float32]],
    ) -> list[npt.NDArray[np.float32]]: ...


def resolve_turn_model(turn_model_path: Path | None, *search_dirs: Path) -> Path | None:
    """Locate a Smart Turn `.onnx` model from explicit path or fallback directories."""
    if turn_model_path is not None:
        if turn_model_path.is_file():
            return turn_model_path
        if turn_model_path.is_dir():
            matches = sorted(p for p in turn_model_path.glob("*.onnx") if p.is_file())
            return matches[0] if matches else None
        return None
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        matches = sorted(p for p in folder.glob("*.onnx") if p.is_file())
        if matches:
            return matches[0]
    return None


def prepare_turn_audio(
    pcm_s16le: bytes,
    *,
    seconds: int = TURN_SECONDS,
    rate: int = TURN_RATE,
) -> npt.NDArray[np.float32]:
    """Normalize `s16le` PCM to float32, truncate tail, and left-pad to `seconds * rate`."""
    target = max(1, seconds * rate)
    usable = len(pcm_s16le) - (len(pcm_s16le) % 2)
    if usable <= 0:
        return np.zeros(target, dtype=np.float32)
    audio = np.frombuffer(pcm_s16le[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    if len(audio) > target:
        return audio[-target:]
    if len(audio) < target:
        return np.pad(audio, (target - len(audio), 0), mode="constant")
    return audio


def _default_feature_extractor() -> _TurnFeatureExtractorProto:
    from faster_whisper.feature_extractor import FeatureExtractor

    extractor = FeatureExtractor(
        feature_size=TURN_N_MELS,
        sampling_rate=TURN_RATE,
        hop_length=160,
        chunk_length=TURN_SECONDS,
        n_fft=400,
    )
    return cast(_TurnFeatureExtractorProto, extractor)


def extract_turn_features(
    audio: npt.NDArray[np.float32],
    *,
    extractor: _TurnFeatureExtractorProto | None = None,
) -> npt.NDArray[np.float32]:
    """Extract `(1, 80, 800)` Whisper log-mel features expected by Smart Turn v3."""
    fe = extractor or _default_feature_extractor()
    mel = np.asarray(fe(audio, padding=0), dtype=np.float32)
    if mel.shape != (TURN_N_MELS, TURN_FRAMES):
        padded = np.zeros((TURN_N_MELS, TURN_FRAMES), dtype=np.float32)
        mels = min(TURN_N_MELS, mel.shape[0])
        frames = min(TURN_FRAMES, mel.shape[1])
        padded[:mels, :frames] = mel[:mels, -frames:]
        mel = padded
    return np.expand_dims(mel, axis=0).astype(np.float32)


def _default_turn_session(model_path: Path) -> _OnnxSessionProto:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    sess = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
        sess_options=opts,
    )
    return cast(_OnnxSessionProto, sess)


class SmartTurnDetector:
    """Audio-native Smart Turn v3.2 classifier over pure `onnxruntime`."""

    def __init__(
        self,
        model_path: Path,
        *,
        rate: int = TURN_RATE,
        logger: VoiceLogger | None = None,
        session_factory: Callable[[Path], object] | None = None,
        feature_extractor: _TurnFeatureExtractorProto | None = None,
    ) -> None:
        self.model_path = model_path
        self._rate = rate
        self._logger = logger
        self._session: _OnnxSessionProto | None = None
        self._input_name: str = "input_features"
        self._extractor: _TurnFeatureExtractorProto | None = feature_extractor

        try:
            raw_sess = (session_factory or _default_turn_session)(model_path)
            sess = cast(_OnnxSessionProto, raw_sess)
            inputs = list(sess.get_inputs())
            if inputs and inputs[0].name:
                self._input_name = str(inputs[0].name)
            if self._extractor is None:
                self._extractor = _default_feature_extractor()
            self._session = sess
        except Exception as exc:
            self._session = None
            if self._logger is not None:
                self._logger.log(
                    f"turn: failed to load Smart Turn ({exc}); falling back to text heuristics"
                )

    @property
    def ready(self) -> bool:
        return self._session is not None and self._extractor is not None

    def predict_end_of_turn(self, pcm_s16le: bytes) -> float | None:
        """Return Smart Turn v3.2 end-of-turn probability `[0..1]`, or None on error."""
        if self._session is None or self._extractor is None:
            return None
        try:
            audio = prepare_turn_audio(pcm_s16le, seconds=TURN_SECONDS, rate=self._rate)
            features = extract_turn_features(audio, extractor=self._extractor)
            outputs = self._session.run(None, {self._input_name: features})
            prob = float(np.asarray(outputs[0], dtype=np.float32).ravel()[0])
            if not np.isfinite(prob):
                return None
            return max(0.0, min(1.0, prob))
        except Exception as exc:
            if self._logger is not None:
                self._logger.log(f"turn: inference error ({exc})")
            return None
