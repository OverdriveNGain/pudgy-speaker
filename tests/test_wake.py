"""Tests for wake-word matching and wake-phrase stripping."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from pudgy.logging import VoiceLogger
from pudgy.wake import (
    OnnxWakeSpotter,
    is_wake,
    looks_like_wake_name,
    resolve_wake_onnx_models,
    strip_wake,
)


@pytest.mark.parametrize(
    "word",
    ["pudgy", "budgie", "paji", "pajima", "pudguru", "fudgy", "punchy", "pungi"],
)
def test_known_wake_variants(word: str) -> None:
    assert looks_like_wake_name(word)


def test_short_words_never_fuzzy_match() -> None:
    assert not looks_like_wake_name("pud")
    assert not looks_like_wake_name("hey")


def test_is_wake_requires_prefix_by_default() -> None:
    assert is_wake("Hey Pudgy")
    assert is_wake("Okay budgie")
    assert not is_wake("Pudgy")
    assert not is_wake("Pudgy remind me to call the dentist")


@pytest.mark.parametrize(
    "transcript",
    ["Thank you very much.", "Keep edgy", ""],
)
def test_background_speech_rejected(transcript: str) -> None:
    assert not is_wake(transcript)
    assert not is_wake(transcript, allow_bare=True)


def test_allow_bare_accepts_name_plus_command() -> None:
    assert is_wake("Pudgy remind me to call the dentist", allow_bare=True)
    assert is_wake("pudgy, what time is the meeting", allow_bare=True)


@pytest.mark.parametrize(
    "transcript",
    ["Pudgy", "Pudgy?", "pudgy go", "", "I'll give Pudgy.", "Look at my budget"],
)
def test_allow_bare_rejects_name_without_trailing_command(transcript: str) -> None:
    assert not is_wake(transcript, allow_bare=True)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hey pudgy set a timer", "set a timer"),
        ("So anyway hey pudgy set a timer", "set a timer"),
        ("Okay fudgy, turn it up", "turn it up"),
        ("Okay Pudgy, what time is it", "what time is it"),
        ("Hey budgie are you there", "are you there"),
        ("I'll give Pudgy.", ""),
        ("set a timer", "set a timer"),
    ],
)
def test_strip_wake(raw: str, expected: str) -> None:
    assert strip_wake(raw) == expected


def test_resolve_wake_onnx_models(tmp_path: Path) -> None:
    wake_dir = tmp_path / "wake"
    assert resolve_wake_onnx_models(None, wake_dir) == ()

    wake_dir.mkdir()
    hey = wake_dir / "hey_pudgy.onnx"
    okay = wake_dir / "okay_pudgy.onnx"
    (wake_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    hey.write_bytes(b"a")
    okay.write_bytes(b"b")
    assert resolve_wake_onnx_models(None, wake_dir) == (hey, okay)
    assert resolve_wake_onnx_models(hey, wake_dir) == (hey,)
    assert resolve_wake_onnx_models(wake_dir / "missing.onnx", wake_dir) == ()


def test_onnx_wake_spotter_buffers_80ms_frames_and_resets(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    m1 = tmp_path / "hey_pudgy.onnx"
    m2 = tmp_path / "okay_pudgy.onnx"
    m1.write_bytes(b"1")
    m2.write_bytes(b"2")

    class _FakeOwwModel:
        def __init__(self) -> None:
            self.frames: list[int] = []
            self.resets = 0

        def predict(self, samples: npt.NDArray[np.int16]) -> dict[str, float]:
            self.frames.append(int(samples.shape[0]))
            if len(self.frames) == 2:
                return {"hey_pudgy": 0.4, "okay_pudgy": 0.88}
            return {"hey_pudgy": 0.1, "okay_pudgy": 0.2}

        def reset(self) -> None:
            self.resets += 1

    fake_model = _FakeOwwModel()
    spotter = OnnxWakeSpotter(
        [m1, m2],
        threshold=0.5,
        logger=logger,
        model_factory=lambda paths: fake_model,
    )
    assert spotter.ready is True
    assert spotter.model_names == ("hey_pudgy", "okay_pudgy")

    # 1500 bytes < 2560 frame -> buffered, no prediction yet.
    assert spotter.detect(b"\x00" * 1500) is None
    assert fake_model.frames == []

    # Next 4000 bytes -> 5500 total = 2 full 2560-byte frames + 380 left over; frame 2 hits.
    hit = spotter.detect(b"\x01" * 4000)
    assert hit == ("okay_pudgy", 0.88)
    assert fake_model.frames == [1280, 1280]

    spotter.reset()
    assert fake_model.resets == 1
    # After reset, 2200 bytes does not combine with previous 380 leftover.
    assert spotter.detect(b"\x00" * 2200) is None
    assert fake_model.frames == [1280, 1280]


def test_onnx_wake_spotter_handles_missing_openwakeword(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    m1 = tmp_path / "hey_pudgy.onnx"
    m1.write_bytes(b"1")

    def _missing_pkg(_paths: list[str]) -> object:
        raise ImportError("No module named 'openwakeword'")

    spotter = OnnxWakeSpotter([m1], logger=logger, model_factory=_missing_pkg)
    assert spotter.ready is False
    assert any("openwakeword" in m for _, m in logger.recent_entries())
