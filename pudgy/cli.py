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
from pudgy.logging import VoiceLogger
from pudgy.loop import VoiceLoop
from pudgy.notify import UnwokenNotifier
from pudgy.state import LoopState
from pudgy.transcribe import WhisperTranscriber
from pudgy.tts import Speaker


class CliSpeakerProto(Protocol):
    """TTS interface used by the `say` subcommand."""

    def speak(self, text: str, timing: dict[str, float] | None = None) -> None: ...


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


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; bare invocation starts the dev dashboard."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--backend",
        choices=("linux", "darwin"),
        default=None,
        help="audio backend (default: this platform)",
    )
    common.add_argument(
        "--device",
        default=None,
        help='input device: macOS avfoundation spec (:default) or "list"',
    )
    common.add_argument(
        "--agent-cmd",
        default=None,
        help="agent command template with {session} and {message}",
    )
    common.add_argument(
        "--mock-agent",
        action="store_true",
        help="canned agent replies, no OpenClaw gateway needed",
    )
    common.add_argument(
        "--headless",
        action="store_true",
        help="plain loop, no terminal dashboard (server mode)",
    )
    ap = argparse.ArgumentParser(description="Pudgy local voice loop (M1A)", parents=[common])
    sub = ap.add_subparsers(dest="cmd", required=False)
    p_run = sub.add_parser("run", parents=[common], help="plain loop (alias for --headless)")
    p_run.add_argument("--seconds", type=float, default=None)
    p_run.add_argument("--once", action="store_true")
    p_rec = sub.add_parser("record", parents=[common])
    p_rec.add_argument("--seconds", type=float, default=4.0)
    p_say = sub.add_parser("say", parents=[common])
    p_say.add_argument("text")
    sub.add_parser("chime", parents=[common])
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


def main(
    argv: Sequence[str] | None = None,
    *,
    backend_factory: Callable[[str | None, str | None], AudioBackend] | None = None,
    loop_factory: Callable[[Settings, AudioBackend], CliLoopProto] | None = None,
    ui_entrypoint: Callable[[CliLoopProto], int] | None = None,
) -> int:
    """Parse CLI args, validate backend, and dispatch to the requested command."""
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    settings = Settings.from_env(
        agent_cmd=args.agent_cmd,
        mock_agent=bool(args.mock_agent),
    )
    make_backend = backend_factory or (
        lambda name, dev: get_backend(name, dev, card=settings.card, rate=settings.rate)
    )
    try:
        backend = make_backend(args.backend, args.device)
    except BackendError as exc:
        print(f"backend: {exc}", file=sys.stderr)
        return 2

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
    cmd = getattr(args, "cmd", None)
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
