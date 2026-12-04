"""Tests for wake-word matching and wake-phrase stripping."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pytest

from pudgy.logging import VoiceLogger
from pudgy.wake import (
    OnnxWakeSpotter,
    is_wake,
    load_wake_registry,
    looks_like_wake_name,
    resolve_wake_feature_models,
    resolve_wake_onnx_models,
    strip_wake,
    wake_words_for_models,
    wake_words_for_names,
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
    state_wake = tmp_path / "state_wake"
    models_wake = tmp_path / "models_wake"
    assert resolve_wake_onnx_models(None, state_wake, models_wake) == ()

    state_wake.mkdir()
    (models_wake / "features").mkdir(parents=True)
    # Shared feature files inside features/ must never be treated as wake classifiers.
    (models_wake / "features" / "melspectrogram.onnx").write_bytes(b"feat")
    (models_wake / "features" / "embedding_model.onnx").write_bytes(b"feat")

    hey_state = state_wake / "hey_pudgy.onnx"
    hey_repo = models_wake / "hey_pudgy.onnx"
    okay_repo = models_wake / "okay_pudgy.onnx"
    (models_wake / "README.md").write_text("docs", encoding="utf-8")
    hey_state.write_bytes(b"state")
    hey_repo.write_bytes(b"repo")
    okay_repo.write_bytes(b"okay")

    # state_wake wins on name collision, and okay_pudgy from models_wake is still included.
    assert resolve_wake_onnx_models(None, state_wake, models_wake) == (hey_state, okay_repo)
    assert resolve_wake_onnx_models(hey_repo, state_wake, models_wake) == (hey_repo,)
    assert resolve_wake_onnx_models(state_wake / "missing.onnx", state_wake, models_wake) == ()
    assert resolve_wake_feature_models(models_wake / "features") == (
        models_wake / "features" / "melspectrogram.onnx",
        models_wake / "features" / "embedding_model.onnx",
    )


def test_onnx_wake_spotter_streaming_math_warmup_and_reset(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    feats_dir = tmp_path / "features"
    feats_dir.mkdir()
    mel_path = feats_dir / "melspectrogram.onnx"
    emb_path = feats_dir / "embedding_model.onnx"
    mel_path.write_bytes(b"m")
    emb_path.write_bytes(b"e")
    m1 = tmp_path / "hey_pudgy.onnx"
    m2 = tmp_path / "okay_pudgy.onnx"
    m1.write_bytes(b"1")
    m2.write_bytes(b"2")

    mel_inputs: list[npt.NDArray[np.float32]] = []
    emb_inputs: list[tuple[int, ...]] = []
    cls_calls: dict[str, int] = {"hey_pudgy": 0, "okay_pudgy": 0}

    class _FakeMelSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input", shape=["batch", "samples"])]

        def run(self, _out: object, feeds: dict[str, npt.NDArray[np.float32]]) -> list[object]:
            x = feeds["input"]
            mel_inputs.append(x)
            frames = max(1, (x.shape[1] - 480) // 160 + 1)
            return [np.zeros((1, 1, frames, 32), dtype=np.float32)]

    class _FakeEmbSession:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input_1", shape=["batch", 76, 32, 1])]

        def run(self, _out: object, feeds: dict[str, npt.NDArray[np.float32]]) -> list[object]:
            x = feeds["input_1"]
            emb_inputs.append(tuple(int(d) for d in x.shape))
            # Check melspec / 10 + 2 transform produced ~2.0 values for zero mel output.
            assert float(np.min(x)) >= 0.99
            return [np.zeros((x.shape[0], 1, 1, 96), dtype=np.float32)]

    class _FakeClsSession:
        def __init__(self, name: str) -> None:
            self._name = name

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="cls_in", shape=["batch", 16, 96])]

        def run(self, _out: object, feeds: dict[str, npt.NDArray[np.float32]]) -> list[object]:
            x = feeds["cls_in"]
            assert x.shape == (1, 16, 96)
            cls_calls[self._name] += 1
            score = 0.88 if (self._name == "okay_pudgy" and cls_calls[self._name] >= 2) else 0.1
            return [np.array([[score]], dtype=np.float32)]

    def _factory(path: Path) -> object:
        if path == mel_path:
            return _FakeMelSession()
        if path == emb_path:
            return _FakeEmbSession()
        return _FakeClsSession(path.stem)

    spotter = OnnxWakeSpotter(
        [m1, m2],
        features_dir=feats_dir,
        threshold=0.5,
        logger=logger,
        session_factory=_factory,
    )
    assert spotter.ready is True
    assert spotter.model_names == ("hey_pudgy", "okay_pudgy")
    # Seed feature init fed raw unscaled int16 (not divided by 32768.0).
    assert float(np.max(np.abs(mel_inputs[0]))) > 10.0

    # First 5 frames are suppressed even cleanly during startup warmup.
    for _ in range(5):
        assert spotter.detect(b"\x10\x00" * 1280) is None
    assert cls_calls == {"hey_pudgy": 0, "okay_pudgy": 0}

    # Frame 6 runs classifiers (call #1 -> 0.1); frame 7 hits okay_pudgy=0.88.
    assert spotter.detect(b"\x10\x00" * 1280) is None
    hit = spotter.detect(b"\x10\x00" * 1280)
    assert hit is not None
    assert hit[0] == "okay_pudgy"
    assert hit[1] == pytest.approx(0.88)

    spotter.reset()
    # Partial chunk (< 2560 bytes) is buffered without running classifiers.
    assert spotter.detect(b"\x00" * 1000) is None


def test_real_feature_extractors_stream_without_error(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    features_dir = Path(__file__).resolve().parent.parent / "models" / "wake" / "features"
    assert resolve_wake_feature_models(features_dir) is not None

    fake_cls = tmp_path / "hey_pudgy.onnx"
    fake_cls.write_bytes(b"cls")
    seen_feats: list[npt.NDArray[np.float32]] = []

    class _SpyClassifier:
        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name="input", shape=[1, 16, 96])]

        def run(self, _out: object, feeds: dict[str, npt.NDArray[np.float32]]) -> list[object]:
            seen_feats.append(feeds["input"])
            return [np.array([[0.05]], dtype=np.float32)]

    default_factory = OnnxWakeSpotter._compute_mel  # ensure class untouched
    assert default_factory is not None

    from pudgy.wake import _default_onnx_session

    spotter = OnnxWakeSpotter(
        [fake_cls],
        features_dir=features_dir,
        threshold=0.5,
        logger=logger,
        session_factory=lambda p: _SpyClassifier() if p == fake_cls else _default_onnx_session(p),
    )
    assert spotter.ready is True
    # Feed 8 * 80 ms chunks (past 5-frame warmup -> 3 classifier checks).
    for _ in range(8):
        assert spotter.detect(b"\x00" * 2560) is None
    assert len(seen_feats) == 3
    assert all(f.shape == (1, 16, 96) and np.isfinite(f).all() for f in seen_feats)


def test_onnx_wake_spotter_handles_missing_features_dir(
    tmp_path: Path,
    logger: VoiceLogger,
) -> None:
    m1 = tmp_path / "hey_pudgy.onnx"
    m1.write_bytes(b"1")
    spotter = OnnxWakeSpotter([m1], features_dir=tmp_path / "missing_feats", logger=logger)
    assert spotter.ready is False
    assert any("feature extractors missing" in m for _, m in logger.recent_entries())


def test_wake_registry_active_selection_and_wake_words(tmp_path: Path) -> None:
    wake_dir = tmp_path / "wake"
    wake_dir.mkdir()
    m1 = wake_dir / "model_a.onnx"
    m2 = wake_dir / "model_b.onnx"
    m1.write_bytes(b"a")
    m2.write_bytes(b"b")
    manifest = {
        "active": "model_b.onnx",
        "models": {
            "model_a.onnx": {"wake_words": ["hey pudgy", "okay pudgy"]},
            "model_b.onnx": {"wake_words": ["hey pudgy", "okay pudgy", "hello pudgy"]},
        },
    }
    (wake_dir / "models.json").write_text(json.dumps(manifest), encoding="utf-8")

    reg = load_wake_registry(wake_dir)
    assert reg.active == ("model_b.onnx",)
    assert resolve_wake_onnx_models(None, wake_dir) == (m2,)
    assert resolve_wake_onnx_models(None, wake_dir, active="model_a") == (m1,)
    assert resolve_wake_onnx_models(None, wake_dir, active="all") == (m1, m2)
    assert resolve_wake_onnx_models(None, wake_dir, active="missing_model") == ()
    assert wake_words_for_models((m2,), reg) == ("hey pudgy", "okay pudgy", "hello pudgy")
    assert wake_words_for_names(("model_a", "model_b"), reg) == (
        "hey pudgy",
        "okay pudgy",
        "hello pudgy",
    )

    # Corrupt models.json is tolerated gracefully without crashing.
    bad_dir = tmp_path / "bad_wake"
    bad_dir.mkdir()
    (bad_dir / "models.json").write_text("{not valid json", encoding="utf-8")
    m_fallback = bad_dir / "solo.onnx"
    m_fallback.write_bytes(b"s")
    assert load_wake_registry(bad_dir).models == {}
    assert resolve_wake_onnx_models(None, bad_dir) == (m_fallback,)


def test_repo_models_wake_manifest_resolves_active_model() -> None:
    repo_wake_dir = Path(__file__).resolve().parent.parent / "models" / "wake"
    reg = load_wake_registry(repo_wake_dir)
    assert reg.active == ("pudgy_hey_okay.onnx", "pudgy_hello.onnx")
    active_paths = resolve_wake_onnx_models(None, repo_wake_dir)
    assert [p.name for p in active_paths] == ["pudgy_hey_okay.onnx", "pudgy_hello.onnx"]
    assert all(path.is_file() for path in active_paths)
    words = wake_words_for_models(active_paths, reg)
    assert words == ("hey pudgy", "okay pudgy", "hello pudgy")
