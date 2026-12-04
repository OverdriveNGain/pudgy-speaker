"""Preflight environment diagnostics (`pudgy_voice.py doctor`)."""
from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pudgy.audio import discover_bundled_silero_vad, is_pcm_wav
from pudgy.backends import AudioBackend, BackendError
from pudgy.config import Settings
from pudgy.jev import DEFAULT_OPENROUTER_MODEL, DEFAULT_TYPESAFE_MODEL
from pudgy.turn import resolve_turn_model
from pudgy.wake import (
    load_wake_registry,
    resolve_wake_feature_models,
    resolve_wake_onnx_models,
    wake_words_for_models,
)

CheckStatus = Literal["ok", "warn", "fail"]


@dataclass(frozen=True)
class CheckResult:
    """Single preflight check outcome."""

    name: str
    status: CheckStatus
    detail: str


def _default_module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_doctor(
    settings: Settings,
    backend: AudioBackend,
    *,
    which: Callable[[str], str | None] = shutil.which,
    module_exists: Callable[[str], bool] = _default_module_exists,
) -> list[CheckResult]:
    """Run non-destructive environment and asset checks."""
    results: list[CheckResult] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    py_status: CheckStatus = "ok" if sys.version_info >= (3, 10) else "fail"
    results.append(CheckResult("python", py_status, py_ver))

    for mod in ("faster_whisper", "numpy"):
        ok = module_exists(mod)
        results.append(
            CheckResult(
                f"pkg:{mod}",
                "ok" if ok else "fail",
                "importable" if ok else "missing",
            )
        )

    try:
        backend.check()
        results.append(CheckResult("backend", "ok", backend.describe()))
    except BackendError as exc:
        results.append(CheckResult("backend", "fail", str(exc)))

    ffmpeg_path = which("ffmpeg")
    results.append(
        CheckResult(
            "bin:ffmpeg",
            "ok" if ffmpeg_path else "fail",
            ffmpeg_path or "missing",
        )
    )

    piper_exe = which("piper") or os.path.expanduser("~/.local/bin/piper")
    piper_bin_ok = os.path.exists(piper_exe)
    piper_model_ok = settings.piper_model_path.exists()
    if piper_bin_ok and piper_model_ok:
        results.append(
            CheckResult("tts:piper", "ok", f"{piper_exe} ({settings.piper_model_path.name})")
        )
    else:
        missing = [
            label
            for label, ok in (("binary", piper_bin_ok), ("model", piper_model_ok))
            if not ok
        ]
        # On macOS `/usr/bin/say` serves as dev fallback if present.
        if backend.name == "darwin":
            say_path = which("say")
            piper_status: CheckStatus = "warn" if say_path else "fail"
            fallback_note = (
                "(macOS say fallback available)" if say_path else "(and macOS say missing)"
            )
            detail = f"missing {', '.join(missing)} {fallback_note}"
        else:
            piper_status = "fail"
            detail = f"missing {', '.join(missing)}"
        results.append(CheckResult("tts:piper", piper_status, detail))

    if settings.mock_agent:
        results.append(CheckResult("agent", "ok", "mock mode"))
    else:
        try:
            tokens = shlex.split(settings.agent_cmd_template)
        except ValueError as exc:
            results.append(CheckResult("agent", "fail", f"invalid command template: {exc}"))
        else:
            if not tokens:
                results.append(CheckResult("agent", "fail", "agent_cmd_template is empty"))
            else:
                agent_bin = tokens[0]
                agent_path = which(agent_bin)
                results.append(
                    CheckResult(
                        f"bin:{agent_bin}",
                        "ok" if agent_path else "warn",
                        agent_path or "not on PATH (pass --mock-agent for offline dev)",
                    )
                )

    if not settings.vad_enabled:
        results.append(CheckResult("vad:silero", "ok", "disabled (loudness gate)"))
    else:
        bundled = discover_bundled_silero_vad() if settings.vad_model_path is None else None
        vad_path = settings.vad_model_path or bundled
        model_ok = vad_path is not None and vad_path.is_file()
        ort_ok = module_exists("onnxruntime")
        if model_ok and ort_ok and vad_path is not None:
            suffix = " (bundled)" if bundled is not None else ""
            results.append(CheckResult("vad:silero", "ok", f"{vad_path}{suffix}"))
        elif settings.vad_model_path is not None:
            gaps = [
                label
                for label, ok in (("model missing", model_ok), ("onnxruntime missing", ort_ok))
                if not ok
            ]
            results.append(CheckResult("vad:silero", "fail", ", ".join(gaps)))
        else:
            results.append(
                CheckResult(
                    "vad:silero",
                    "warn",
                    "unavailable (falling back to loudness gate)",
                )
            )

    wake_models = resolve_wake_onnx_models(
        settings.wake_onnx_path,
        settings.wake_dir,
        settings.models_wake_dir,
        active=settings.wake_active,
    )
    reg_dirs = [settings.wake_dir, settings.models_wake_dir]
    if settings.wake_onnx_path is not None:
        reg_dirs.insert(
            0,
            settings.wake_onnx_path
            if settings.wake_onnx_path.is_dir()
            else settings.wake_onnx_path.parent,
        )
    registry = load_wake_registry(*reg_dirs)
    features = resolve_wake_feature_models(settings.wake_features_dir)
    ort_ok_wake = module_exists("onnxruntime")
    requested_wake = settings.wake_active or ", ".join(registry.active)
    if settings.wake_onnx_path is not None and not wake_models:
        results.append(
            CheckResult("wake:onnx", "fail", f"model not found: {settings.wake_onnx_path}")
        )
    elif not wake_models and requested_wake:
        results.append(
            CheckResult("wake:onnx", "fail", f"active model not found: {requested_wake}")
        )
    elif wake_models:
        names = ", ".join(p.name for p in wake_models)
        words = wake_words_for_models(wake_models, registry)
        words_note = f" ({', '.join(words)})" if words else ""
        reg_note = f" [{len(registry.models)} registered]" if registry.models else ""
        detail = f"{names}{words_note}{reg_note}"
        if features is not None and ort_ok_wake:
            results.append(CheckResult("wake:onnx", "ok", detail))
        else:
            missing_wake = [
                label
                for label, ok in (
                    ("feature extractors missing", features is not None),
                    ("onnxruntime missing", ort_ok_wake),
                )
                if not ok
            ]
            results.append(
                CheckResult("wake:onnx", "fail", f"{detail} ({', '.join(missing_wake)})")
            )
    else:
        if features is not None and ort_ok_wake:
            results.append(
                CheckResult(
                    "wake:onnx",
                    "ok",
                    "ready (drop *.onnx into models/wake/ for instant wake; using Whisper wake)",
                )
            )
        else:
            results.append(
                CheckResult(
                    "wake:onnx",
                    "warn",
                    "feature extractors unavailable (using Whisper wake)",
                )
            )

    if not settings.turn_enabled:
        results.append(CheckResult("turn:smart-turn", "ok", "disabled (text heuristics)"))
    else:
        turn_model = resolve_turn_model(
            settings.turn_model_path,
            settings.turn_dir,
            settings.models_turn_dir,
        )
        if turn_model is not None and ort_ok_wake:
            results.append(CheckResult("turn:smart-turn", "ok", str(turn_model)))
        elif settings.turn_model_path is not None:
            gaps = [
                label
                for label, ok in (
                    ("model missing", turn_model is not None),
                    ("onnxruntime missing", ort_ok_wake),
                )
                if not ok
            ]
            results.append(CheckResult("turn:smart-turn", "fail", ", ".join(gaps)))
        else:
            results.append(
                CheckResult(
                    "turn:smart-turn",
                    "warn",
                    "model unavailable (using text heuristics)",
                )
            )

    if settings.translate_cmd is not None:
        try:
            tr_tokens = shlex.split(settings.translate_cmd)
        except ValueError as exc:
            results.append(CheckResult("tts:translate", "fail", f"invalid translate_cmd: {exc}"))
        else:
            if not tr_tokens:
                results.append(CheckResult("tts:translate", "fail", "translate_cmd is empty"))
            else:
                tr_path = which(tr_tokens[0])
                results.append(
                    CheckResult(
                        "tts:translate",
                        "ok" if tr_path else "fail",
                        tr_path or f"{tr_tokens[0]} not on PATH",
                    )
                )

    if not settings.jev_enabled or settings.mock_agent:
        reason = "disabled (--mock-agent)" if settings.mock_agent else "disabled (local rules)"
        results.append(CheckResult("followup:jev", "ok", reason))
    elif settings.typesafe_api_key:
        model = settings.jev_model or DEFAULT_TYPESAFE_MODEL
        results.append(CheckResult("followup:jev", "ok", f"typesafe ({model})"))
    elif settings.openrouter_api_key:
        model = settings.jev_model or DEFAULT_OPENROUTER_MODEL
        results.append(CheckResult("followup:jev", "ok", f"openrouter ({model})"))
    else:
        results.append(
            CheckResult(
                "followup:jev",
                "ok",
                "local rules (set TYPESAFE_API_KEY or OPENROUTER_API_KEY for Jev)",
            )
        )

    chime_paths = (
        ("up", settings.chime_up_path),
        ("down", settings.chime_down_path),
        ("ack", settings.chime_ack_path),
    )
    ready_chimes = [name for name, p in chime_paths if is_pcm_wav(p, rate=48000, channels=2)]
    results.append(
        CheckResult(
            "chimes",
            "ok" if len(ready_chimes) == 3 else "warn",
            f"{len(ready_chimes)}/3 cached (48k stereo)",
        )
    )

    if backend.name == "linux":
        devices = backend.list_devices()
        results.append(
            CheckResult(
                "alsa:devices",
                "ok" if devices else "warn",
                f"{len(devices)} device line(s)" if devices else "none reported",
            )
        )

    return results


def format_doctor_report(results: Sequence[CheckResult]) -> tuple[str, int]:
    """Format diagnostic checks into a human-readable table and exit code."""
    tag = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = [f"{tag[r.status]} {r.name:<16} {r.detail}" for r in results]
    has_fail = any(r.status == "fail" for r in results)
    return "\n".join(lines), (1 if has_fail else 0)
