"""CLI parser, dependency wiring, and command dispatch."""
from __future__ import annotations

import argparse
import sys
import threading
from collections.abc import Callable, Sequence
from typing import Protocol

from pudgy.agent import AgentClient
from pudgy.backends import AudioBackend, BackendError, get_backend
from pudgy.chime import ChimeManager
from pudgy.config import Settings
from pudgy.doctor import format_doctor_report, run_doctor
from pudgy.logging import VoiceLogger
from pudgy.loop import VoiceLoop
from pudgy.notify import UnwokenNotifier
from pudgy.state import LoopState
from pudgy.stats import format_stats, iter_log_lines, parse_log_stats
from pudgy.transcribe import WhisperTranscriber
from pudgy.tts import Speaker


class CliSpeakerProto(Protocol):
    """TTS interface used by the `say` subcommand."""

    def speak(
        self,
        text: str,
        timing: dict[str, float] | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool: ...


class CliChimesProto(Protocol):
    """Chime interface used by the `chime` subcommand."""

    def regenerate_and_play_all(self) -> int: ...


class CliLoopProto(Protocol):
    """Loop interface dispatched by CLI subcommands and the dev UI."""

    settings: Settings
    state: LoopState
    logger: VoiceLogger

    @property
    def speaker(self) -> CliSpeakerProto: ...

    @property
    def chimes(self) -> CliChimesProto: ...

    def record(self, seconds: float = 4.0) -> int: ...

    def run(
        self,
        *,
        seconds: float | None = None,
        once: bool = False,
        stop_event: threading.Event | None = None,
    ) -> int: ...

    def terminate_mic(self) -> None: ...


def _make_common_parser(*, suppress_defaults: bool) -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    none_default: object = argparse.SUPPRESS if suppress_defaults else None
    false_default: object = argparse.SUPPRESS if suppress_defaults else False
    common.add_argument(
        "--backend",
        choices=("linux", "darwin"),
        default=none_default,
        help="audio backend (default: this platform)",
    )
    common.add_argument(
        "--device",
        default=none_default,
        help=(
            'audio device: macOS avfoundation (:default, :1), '
            'Linux ALSA card (hw:1,0, auto), or "list"'
        ),
    )
    common.add_argument(
        "--agent-cmd",
        default=none_default,
        help="agent command template with {session} and {message}",
    )
    common.add_argument(
        "--mock-agent",
        action="store_true",
        default=false_default,
        help="canned agent replies, no OpenClaw gateway needed",
    )
    common.add_argument(
        "--headless",
        action="store_true",
        default=false_default,
        help="plain loop, no terminal dashboard (server mode)",
    )
    common.add_argument(
        "--barge-in",
        action="store_true",
        default=none_default,
        help="allow interrupting TTS playback with voice stop/wake",
    )
    common.add_argument(
        "--no-confirm-destructive",
        action="store_true",
        default=false_default,
        help="skip spoken confirmation before destructive commands",
    )
    common.add_argument(
        "--wake-model",
        default=none_default,
        help='active ONNX wake model name from models/wake/models.json (or "all")',
    )
    return common


_CLI_EPILOG: str = """\
modes & assets:
  bare invocation    interactive dev dashboard (keys: q quit, l filter, d dump, r reset, ? help)
  run / --headless   plain stdout/log loop for systemd (never imports curses)
  observe            read-only live dashboard attached to a running headless daemon
  flags              common flags work either before or after a subcommand
  config precedence  CLI flags > PUDGY_* env vars > pudgy.toml > defaults
  bundled/tracked    Silero VAD auto-loads from faster-whisper; Smart Turn v3.2 prosody from
                     models/turn/; custom ONNX wake models from models/wake/ (models.json)

examples:
  pudgy_voice.py --mock-agent                offline dev UI with canned agent replies
  pudgy_voice.py --barge-in run --once       single headless turn with voice barge-in
  pudgy_voice.py observe                     attach read-only dashboard to running service (SSH)
  pudgy_voice.py doctor                      preflight check of audio, VAD, wake, and TTS
  pudgy_voice.py stats --days 7              wake hit rate and latency summary
"""


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; bare invocation starts the dev dashboard."""
    root_common = _make_common_parser(suppress_defaults=False)
    sub_common = _make_common_parser(suppress_defaults=True)
    ap = argparse.ArgumentParser(
        description="Pudgy local voice loop (M1A)",
        epilog=_CLI_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[root_common],
    )
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_run = sub.add_parser(
        "run",
        parents=[sub_common],
        help="plain headless voice loop (server mode, alias for --headless)",
        description="Run the plain headless wake/command/reply loop without curses.",
    )
    p_run.add_argument(
        "--seconds",
        type=float,
        default=None,
        help="stop after N seconds (optional)",
    )
    p_run.add_argument("--once", action="store_true", help="exit after one completed wake turn")

    p_rec = sub.add_parser(
        "record",
        parents=[sub_common],
        help="record a short mic clip and print level + transcript",
        description="Capture a short PCM clip to state/voice/cmd.wav and print level/transcript.",
    )
    p_rec.add_argument(
        "--seconds",
        type=float,
        default=4.0,
        help="capture duration in seconds (default: 4.0)",
    )

    p_say = sub.add_parser(
        "say",
        parents=[sub_common],
        help="speak text through the TTS pipeline",
        description="Synthesize and play text through Piper (or macOS say / nest_say fallback).",
    )
    p_say.add_argument("text", help="text to synthesize and play")

    sub.add_parser(
        "chime",
        parents=[sub_common],
        help="delete, re-render, and play all cached chimes (down, up, ack)",
        description="Regenerate and play all three cached 48 kHz stereo chimes (down, up, ack).",
    )
    sub.add_parser(
        "doctor",
        parents=[sub_common],
        help="run preflight checks on binaries, models, VAD, wake ONNX, and audio",
        description=(
            "Verify Python packages, audio backend, ffmpeg, TTS, Silero VAD, and wake ONNX."
        ),
    )
    p_stats = sub.add_parser(
        "stats",
        parents=[sub_common],
        help="summarize wake hit rate, latencies, and rejections from listen.log(.1)",
        description=(
            "Parse listen.log (and rotated listen.log.1) for wake, safety, and timing stats."
        ),
    )
    p_stats.add_argument("--days", type=int, default=None, help="limit summary to the last N days")
    sub.add_parser(
        "observe",
        parents=[sub_common],
        help="attach read-only live dashboard to a running headless daemon",
        description="Display the live meter, wake info, timings, and logs from a running daemon.",
    )
    return ap


def build_loop(settings: Settings, backend: AudioBackend) -> VoiceLoop:
    """Wire all runtime collaborators explicitly via dependency injection."""
    logger = VoiceLogger(
        settings.log_path,
        max_bytes=settings.log_max_bytes,
        ring_max=settings.log_ring_max,
    )
    state = LoopState(agent=settings.agent_key)
    chimes = ChimeManager(settings, backend, logger)
    transcriber = WhisperTranscriber(settings)
    speaker = Speaker(settings, backend, state, logger)
    agent = AgentClient(settings, chimes, state, logger)
    notifier = UnwokenNotifier(settings, logger)
    return VoiceLoop(
        settings=settings,
        backend=backend,
        state=state,
        logger=logger,
        chimes=chimes,
        transcriber=transcriber,
        speaker=speaker,
        agent=agent,
        notifier=notifier,
    )


def _run_dev_ui(loop: CliLoopProto) -> int:
    """Import `pudgy.ui` lazily so `--headless`/`run` never load curses."""
    from pudgy.ui import main_ui

    return main_ui(loop)


def _run_observe_ui(settings: Settings) -> int:
    """Import `pudgy.ui` lazily so `--headless`/`run` never load curses."""
    from pudgy.ui import main_observe

    return main_observe(settings)


def main(
    argv: Sequence[str] | None = None,
    *,
    backend_factory: Callable[[str | None, str | None], AudioBackend] | None = None,
    loop_factory: Callable[[Settings, AudioBackend], CliLoopProto] | None = None,
    ui_entrypoint: Callable[[CliLoopProto], int] | None = None,
    observe_entrypoint: Callable[[Settings], int] | None = None,
) -> int:
    """Parse CLI args, validate backend, and dispatch to the requested command."""
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    confirm_override = False if args.no_confirm_destructive else None
    settings = Settings.from_env(
        agent_cmd=args.agent_cmd,
        mock_agent=bool(args.mock_agent),
        barge_in=args.barge_in,
        confirm_destructive=confirm_override,
        wake_active=getattr(args, "wake_model", None),
    )
    cmd = getattr(args, "cmd", None)

    if cmd == "stats":
        rotated_log = settings.log_path.with_name(settings.log_path.name + ".1")
        if not settings.log_path.exists() and not rotated_log.exists():
            print(f"stats: no log at {settings.log_path}")
            return 0
        stats = parse_log_stats(
            iter_log_lines(settings.log_path),
            days=getattr(args, "days", None),
        )
        print(format_stats(stats))
        return 0

    if cmd == "observe":
        return (observe_entrypoint or _run_observe_ui)(settings)

    make_backend = backend_factory or (
        lambda name, dev: get_backend(
            name,
            dev,
            card=settings.card,
            card_match=settings.card_match,
            rate=settings.rate,
        )
    )
    try:
        backend = make_backend(args.backend, args.device)
    except BackendError as exc:
        print(f"backend: {exc}", file=sys.stderr)
        return 2

    if cmd == "doctor":
        report, rc = format_doctor_report(run_doctor(settings, backend))
        print(report)
        return rc

    if args.device == "list":
        print(f"backend={backend.name} ({backend.describe()})")
        for line in backend.list_devices():
            print(line)
        return 0

    try:
        backend.check()
    except BackendError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    loop = (loop_factory or build_loop)(settings, backend)
    if cmd == "record":
        return loop.record(float(args.seconds))
    if cmd == "say":
        loop.speaker.speak(str(args.text))
        return 0
    if cmd == "chime":
        return loop.chimes.regenerate_and_play_all()
    if cmd == "run" or args.headless:
        return loop.run(
            seconds=getattr(args, "seconds", None),
            once=bool(getattr(args, "once", False)),
        )
    return (ui_entrypoint or _run_dev_ui)(loop)
