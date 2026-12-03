"""Wake-word matching and wake-phrase stripping."""
from __future__ import annotations

import difflib
import json
import re
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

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


@dataclass(frozen=True)
class WakeModelEntry:
    """Metadata for a single registered ONNX wake classifier."""

    filename: str
    wake_words: tuple[str, ...] = ()
    source: str = ""
    date: str = ""


@dataclass(frozen=True)
class WakeRegistry:
    """Merged wake model manifest loaded from `models.json` across search directories."""

    active: tuple[str, ...] = ()
    models: dict[str, WakeModelEntry] = field(default_factory=dict)
    manifest_path: Path | None = None


def _normalize_active_tokens(raw: object) -> tuple[str, ...]:
    items: list[str] = []
    if isinstance(raw, str):
        items.extend(part.strip() for part in raw.split(","))
    elif isinstance(raw, (list, tuple)):
        for elem in raw:
            if isinstance(elem, str):
                items.extend(part.strip() for part in elem.split(","))
    out: list[str] = []
    seen: set[str] = set()
    for token in items:
        if not token:
            continue
        if token.lower() in ("all", "*"):
            return ("*",)
        filename = token if token.endswith(".onnx") else f"{token}.onnx"
        if filename not in seen:
            seen.add(filename)
            out.append(filename)
    return tuple(out)


def load_wake_registry(*search_dirs: Path) -> WakeRegistry:
    """Load and merge `models.json` manifests (earlier directories take precedence)."""
    active: tuple[str, ...] = ()
    models: dict[str, WakeModelEntry] = {}
    manifest_path: Path | None = None

    for folder in search_dirs:
        if not folder.is_dir():
            continue
        candidate = folder / "models.json"
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if manifest_path is None:
            manifest_path = candidate
        if not active:
            parsed_active = _normalize_active_tokens(payload.get("active"))
            if parsed_active:
                active = parsed_active
        raw_models = payload.get("models")
        if isinstance(raw_models, dict):
            for key, raw_entry in raw_models.items():
                if not isinstance(key, str) or not isinstance(raw_entry, dict):
                    continue
                filename = key.strip()
                if not filename:
                    continue
                if not filename.endswith(".onnx"):
                    filename = f"{filename}.onnx"
                if filename in models:
                    continue
                raw_words = raw_entry.get("wake_words")
                words: list[str] = []
                if isinstance(raw_words, (list, tuple)):
                    for w in raw_words:
                        if isinstance(w, str) and w.strip():
                            words.append(w.strip())
                src = raw_entry.get("source")
                date = raw_entry.get("date")
                models[filename] = WakeModelEntry(
                    filename=filename,
                    wake_words=tuple(words),
                    source=src.strip() if isinstance(src, str) else "",
                    date=date.strip() if isinstance(date, str) else "",
                )

    return WakeRegistry(active=active, models=models, manifest_path=manifest_path)


def _lookup_entry(name: str, registry: WakeRegistry) -> WakeModelEntry | None:
    if name in registry.models:
        return registry.models[name]
    with_ext = name if name.endswith(".onnx") else f"{name}.onnx"
    if with_ext in registry.models:
        return registry.models[with_ext]
    stem = Path(name).stem
    for entry in registry.models.values():
        if Path(entry.filename).stem == stem:
            return entry
    return None


def wake_words_for_names(
    model_names: Sequence[str],
    registry: WakeRegistry,
) -> tuple[str, ...]:
    """Return deduplicated registered wake words for the given model stems or filenames."""
    out: list[str] = []
    seen: set[str] = set()
    for name in model_names:
        entry = _lookup_entry(name, registry)
        if entry is None:
            continue
        for word in entry.wake_words:
            if word not in seen:
                seen.add(word)
                out.append(word)
    return tuple(out)


def wake_words_for_models(
    model_paths: Sequence[Path],
    registry: WakeRegistry,
) -> tuple[str, ...]:
    """Return deduplicated registered wake words for the given `.onnx` model paths."""
    return wake_words_for_names([path.name for path in model_paths], registry)


def resolve_wake_onnx_models(
    wake_onnx_path: Path | None,
    *search_dirs: Path,
    active: str | None = None,
) -> tuple[Path, ...]:
    """Resolve active wake `.onnx` paths from config, `models.json`, or drop-in dirs."""
    if wake_onnx_path is not None:
        if wake_onnx_path.is_dir():
            return tuple(sorted(wake_onnx_path.glob("*.onnx")))
        if wake_onnx_path.is_file():
            return (wake_onnx_path,)
        return ()

    registry = load_wake_registry(*search_dirs)
    selector = _normalize_active_tokens(active) if active and active.strip() else registry.active

    if selector and selector != ("*",):
        found_selected: list[Path] = []
        seen_selected: set[str] = set()
        for filename in selector:
            if filename in seen_selected:
                continue
            for folder in search_dirs:
                if not folder.is_dir():
                    continue
                candidate = folder / filename
                if candidate.is_file():
                    seen_selected.add(filename)
                    found_selected.append(candidate)
                    break
        return tuple(found_selected)

    seen_names: set[str] = set()
    found: list[Path] = []
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.onnx")):
            if path.is_file() and path.name not in seen_names:
                seen_names.add(path.name)
                found.append(path)
    return tuple(found)


def resolve_wake_feature_models(features_dir: Path | None) -> tuple[Path, Path] | None:
    """Locate shared openWakeWord `melspectrogram.onnx` and `embedding_model.onnx`."""
    if features_dir is None:
        return None
    melspec = features_dir / "melspectrogram.onnx"
    embedding = features_dir / "embedding_model.onnx"
    if melspec.is_file() and embedding.is_file():
        return melspec, embedding
    return None


class WakeSpotterProto(Protocol):
    """Optional streaming wake-word spotter interface (e.g. openWakeWord ONNX)."""

    @property
    def ready(self) -> bool: ...

    @property
    def model_names(self) -> tuple[str, ...]: ...

    def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None: ...

    def reset(self) -> None: ...


@dataclass(frozen=True)
class _ClassifierSpec:
    name: str
    session: object
    input_name: str
    n_frames: int


def _default_onnx_session(model_path: Path) -> object:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 4
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
        sess_options=opts,
    )


def _inspect_session_input(
    session: object,
    default_name: str,
    default_frames: int,
) -> tuple[str, int]:
    get_inputs = getattr(session, "get_inputs", None)
    if callable(get_inputs):
        inputs = list(get_inputs())
        if inputs:
            in_name = str(getattr(inputs[0], "name", default_name) or default_name)
            shape = getattr(inputs[0], "shape", None)
            if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                dim = shape[1]
                if isinstance(dim, int) and dim > 0:
                    return in_name, dim
            return in_name, default_frames
    return default_name, default_frames


class OnnxWakeSpotter:
    """Zero-dependency pure-ONNX openWakeWord streaming spotter over custom `.onnx` heads."""

    _FRAME_SAMPLES: int = 1280
    _FRAME_BYTES: int = _FRAME_SAMPLES * 2  # 80 ms of 16 kHz s16le mono
    _MEL_OVERLAP: int = 480  # 160 * 3 samples required for streaming STFT continuity
    _MEL_WINDOW: int = 76
    _MEL_STEP: int = 8
    _MEL_BINS: int = 32
    _MEL_MAX_LEN: int = 970  # ~10 s of 10 ms mel frames
    _EMBED_DIM: int = 96
    _FEAT_MAX_LEN: int = 120  # ~10 s of 80 ms speech embeddings
    _INIT_SUPPRESS_FRAMES: int = 5

    def __init__(
        self,
        model_paths: Sequence[Path],
        *,
        features_dir: Path | None = None,
        threshold: float = 0.5,
        logger: VoiceLogger | None = None,
        session_factory: Callable[[Path], object] | None = None,
    ) -> None:
        self._model_paths = tuple(p for p in model_paths if p.is_file())
        self._threshold = threshold
        self._logger = logger
        self._pcm_buf = bytearray()
        self._raw_buf: deque[int] = deque(maxlen=16000 * 10)
        self._mel_buf: npt.NDArray[np.float32] = np.ones(
            (self._MEL_WINDOW, self._MEL_BINS), dtype=np.float32
        )
        self._feat_buf: npt.NDArray[np.float32] = np.zeros((0, self._EMBED_DIM), dtype=np.float32)
        self._frames_seen: int = 0

        self._melspec_sess: object | None = None
        self._melspec_input: str = "input"
        self._embed_sess: object | None = None
        self._embed_input: str = "input_1"
        self._classifiers: list[_ClassifierSpec] = []
        self._unavailable = len(self._model_paths) == 0

        if not self._unavailable:
            feats = resolve_wake_feature_models(features_dir)
            if feats is None:
                self._unavailable = True
                if self._logger is not None:
                    self._logger.log(
                        "wake: openWakeWord feature extractors missing in "
                        f"{features_dir}; falling back to Whisper wake"
                    )
                return
            factory = session_factory or _default_onnx_session
            try:
                melspec_path, embed_path = feats
                self._melspec_sess = factory(melspec_path)
                self._melspec_input, _ = _inspect_session_input(self._melspec_sess, "input", 1)
                self._embed_sess = factory(embed_path)
                self._embed_input, _ = _inspect_session_input(
                    self._embed_sess, "input_1", self._MEL_WINDOW
                )
                for path in self._model_paths:
                    sess = factory(path)
                    in_name, n_frames = _inspect_session_input(sess, "input", 16)
                    self._classifiers.append(
                        _ClassifierSpec(path.stem, sess, in_name, n_frames)
                    )
                self._init_feature_buffer()
            except Exception as exc:
                self._unavailable = True
                if self._logger is not None:
                    self._logger.log(
                        f"wake: failed to initialize ONNX wake pipeline ({exc}); "
                        "falling back to Whisper wake"
                    )

    @property
    def ready(self) -> bool:
        return (
            not self._unavailable
            and self._melspec_sess is not None
            and self._embed_sess is not None
            and len(self._classifiers) > 0
        )

    @property
    def model_names(self) -> tuple[str, ...]:
        return tuple(p.stem for p in self._model_paths)

    def _run_session(
        self,
        session: object,
        input_name: str,
        tensor: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        run_fn = getattr(session, "run", None)
        if not callable(run_fn):
            raise RuntimeError("ONNX session missing run()")
        out = run_fn(None, {input_name: tensor})
        return np.asarray(out[0], dtype=np.float32)

    def _compute_mel(self, samples_i16: npt.NDArray[np.int16]) -> npt.NDArray[np.float32]:
        if self._melspec_sess is None:
            raise RuntimeError("melspectrogram session unavailable")
        # openWakeWord expects unscaled float32 values in [-32768, 32767] + (x / 10 + 2).
        raw_f32 = samples_i16.astype(np.float32)[None, :]
        spec = self._run_session(self._melspec_sess, self._melspec_input, raw_f32)
        spec_2d = spec.reshape(-1, self._MEL_BINS)
        return spec_2d / 10.0 + 2.0

    def _compute_embeddings(self, windows: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if self._embed_sess is None:
            raise RuntimeError("embedding session unavailable")
        emb = self._run_session(self._embed_sess, self._embed_input, windows)
        return emb.reshape(-1, self._EMBED_DIM)

    def _init_feature_buffer(self) -> None:
        self._raw_buf.clear()
        self._mel_buf = np.ones((self._MEL_WINDOW, self._MEL_BINS), dtype=np.float32)
        self._frames_seen = 0
        rng = np.random.default_rng(0)
        seed_audio = rng.integers(-1000, 1000, size=16000 * 4, dtype=np.int16)
        mel = self._compute_mel(seed_audio)
        windows = [
            mel[i : i + self._MEL_WINDOW]
            for i in range(0, mel.shape[0], self._MEL_STEP)
            if mel[i : i + self._MEL_WINDOW].shape[0] == self._MEL_WINDOW
        ]
        if windows:
            batch = np.expand_dims(np.asarray(windows, dtype=np.float32), axis=-1)
            feats = self._compute_embeddings(batch)
            self._feat_buf = feats[-self._FEAT_MAX_LEN :]
        else:
            self._feat_buf = np.zeros((16, self._EMBED_DIM), dtype=np.float32)

    def reset(self) -> None:
        self._pcm_buf.clear()
        if self.ready:
            self._init_feature_buffer()

    def _step_frame(self, frame_bytes: bytes) -> tuple[str, float] | None:
        samples = np.frombuffer(frame_bytes, dtype=np.int16)
        self._raw_buf.extend(samples.tolist())
        # Need >= 400 samples (done since _FRAME_SAMPLES == 1280); feed last 1280 + 480 overlap.
        tail_count = self._FRAME_SAMPLES + self._MEL_OVERLAP
        raw_tail = np.asarray(
            list(self._raw_buf)[-tail_count:],
            dtype=np.int16,
        )
        new_mel = self._compute_mel(raw_tail)
        self._mel_buf = np.vstack((self._mel_buf, new_mel))[-self._MEL_MAX_LEN :]
        if self._mel_buf.shape[0] >= self._MEL_WINDOW:
            win = self._mel_buf[-self._MEL_WINDOW :][None, :, :, None].astype(np.float32)
            emb = self._compute_embeddings(win)
            self._feat_buf = np.vstack((self._feat_buf, emb))[-self._FEAT_MAX_LEN :]

        self._frames_seen += 1
        if self._frames_seen <= self._INIT_SUPPRESS_FRAMES:
            return None

        best_hit: tuple[str, float] | None = None
        for spec in self._classifiers:
            if self._feat_buf.shape[0] < spec.n_frames:
                continue
            feat_in = self._feat_buf[-spec.n_frames :][None, :, :].astype(np.float32)
            out = self._run_session(spec.session, spec.input_name, feat_in)
            score = float(out.ravel()[0])
            if score >= self._threshold and (best_hit is None or score > best_hit[1]):
                best_hit = (spec.name, score)
        return best_hit

    def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None:
        """Consume raw s16le 16 kHz PCM and return `(model_name, score)` on wake hit."""
        if not self.ready or not pcm_s16le:
            return None
        self._pcm_buf.extend(pcm_s16le)
        best_hit: tuple[str, float] | None = None
        try:
            while len(self._pcm_buf) >= self._FRAME_BYTES:
                frame = bytes(self._pcm_buf[: self._FRAME_BYTES])
                del self._pcm_buf[: self._FRAME_BYTES]
                hit = self._step_frame(frame)
                if hit is not None and (best_hit is None or hit[1] > best_hit[1]):
                    best_hit = hit
        except Exception as exc:
            self._unavailable = True
            self._pcm_buf.clear()
            if self._logger is not None:
                self._logger.log(
                    f"wake: custom wake model error ({exc}); falling back to Whisper wake"
                )
            return None
        return best_hit
