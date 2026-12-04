"""Tests for Smart Turn v3.2 pure-ONNX end-of-turn detector and audio prep."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest

from pudgy.logging import VoiceLogger
from pudgy.turn import (
    TURN_FRAMES,
    TURN_N_MELS,
    TURN_SAMPLES,
    SmartTurnDetector,
    extract_turn_features,
    prepare_turn_audio,
    resolve_turn_model,
)
from tests.conftest import tone_bytes


def test_prepare_turn_audio_left_pads_and_truncates_tail() -> None:
    short = tone_bytes(seconds=0.5, rate=16000)
    prepared_short = prepare_turn_audio(short)
    assert prepared_short.shape == (TURN_SAMPLES,)
    assert prepared_short.dtype == np.float32
    assert float(np.max(np.abs(prepared_short[:8000]))) == 0.0
    assert float(np.max(np.abs(prepared_short[-8000:]))) > 0.1

    too_long = b"\x00\x00" * (TURN_SAMPLES + 4000)
    tail_sample = b"\x00\x10" * 100
    prepared_long = prepare_turn_audio(too_long + tail_sample)
    assert prepared_long.shape == (TURN_SAMPLES,)
    assert float(prepared_long[-1]) == pytest.approx(4096 / 32768.0)


def test_extract_turn_features_shape_and_dtype() -> None:
    audio = np.zeros(TURN_SAMPLES, dtype=np.float32)
    feats = extract_turn_features(audio)
    assert feats.shape == (1, TURN_N_MELS, TURN_FRAMES)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_resolve_turn_model_explicit_and_search_dirs(tmp_path: Path) -> None:
    state_turn = tmp_path / "state" / "turn"
    repo_turn = tmp_path / "models" / "turn"
    assert resolve_turn_model(None, state_turn, repo_turn) is None

    repo_turn.mkdir(parents=True)
    repo_onnx = repo_turn / "smart-turn-v3.2-cpu.onnx"
    repo_onnx.write_bytes(b"r")
    assert resolve_turn_model(None, state_turn, repo_turn) == repo_onnx

    state_turn.mkdir(parents=True)
    state_onnx = state_turn / "custom.onnx"
    state_onnx.write_bytes(b"s")
    assert resolve_turn_model(None, state_turn, repo_turn) == state_onnx
    assert resolve_turn_model(repo_onnx, state_turn, repo_turn) == repo_onnx
    assert resolve_turn_model(tmp_path / "missing.onnx", state_turn, repo_turn) is None


def test_smart_turn_detector_with_fake_session_and_error_handling(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    model = tmp_path / "turn.onnx"
    model.write_bytes(b"onnx")
    seen_shapes: list[tuple[int, ...]] = []

    class _FakeSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input_features")]

        def run(
            self,
            _out: object,
            feeds: dict[str, npt.NDArray[np.float32]],
        ) -> list[npt.NDArray[np.float32]]:
            x = feeds["input_features"]
            seen_shapes.append(tuple(int(d) for d in x.shape))
            return [np.array([[0.87]], dtype=np.float32)]

    detector = SmartTurnDetector(
        model,
        logger=logger,
        session_factory=lambda _p: _FakeSession(),
    )
    assert detector.ready is True
    prob = detector.predict_end_of_turn(tone_bytes(seconds=0.5))
    assert prob == pytest.approx(0.87)
    assert seen_shapes == [(1, TURN_N_MELS, TURN_FRAMES)]

    class _BrokenSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            raise RuntimeError("corrupt onnx")

    broken = SmartTurnDetector(
        model,
        logger=logger,
        session_factory=lambda _p: _BrokenSession(),
    )
    assert broken.ready is False
    assert broken.predict_end_of_turn(tone_bytes(seconds=0.25)) is None
    assert any("failed to load Smart Turn" in m for _, m in logger.recent_entries())


def test_real_smart_turn_v3_onnx_runs_cleanly(logger: VoiceLogger) -> None:
    model = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "turn"
        / "smart-turn-v3.2-cpu.onnx"
    )
    assert model.is_file()
    detector = SmartTurnDetector(model, logger=logger)
    assert detector.ready is True
    prob = detector.predict_end_of_turn(tone_bytes(seconds=0.5))
    assert prob is not None
    assert 0.0 <= prob <= 1.0
