"""Interactive dev dashboard for the Pudgy voice loop (2026-12-03)."""
from __future__ import annotations

import contextlib
import json
import math
import os
import select
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

from pudgy.audio import amplitude_to_dbfs
from pudgy.config import TIMING_ORDER, Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopSnapshot, LoopState, read_published_state

LEVEL_FLOOR_DB: float = -60.0  # left edge of the meter
METER_WIDTH: int = 46  # characters of the input bar
HELP_LINES: tuple[str, ...] = (
    "PUDGY DEV - keys",
    "",
    "  q  quit (stops the loop, releases the mic, restores the terminal)",
    "  l  toggle log filter: everything <-> key events only",
    "  d  dump the full state dict to listen.log",
    "  r  reset the level meter and the peak hold",
    "  ?  toggle this help",
    "",
    "  bare run = this dashboard; --headless / run = plain server loop",
    "  --mock-agent (offline), --barge-in, --no-confirm-destructive",
    "  --wake-model <name> (pick active ONNX wake model from models.json or 'all')",
    "  --backend linux|darwin, --device :default|list (macOS) / hw:1,0|auto (Linux)",
    "  overrides: CLI flags > PUDGY_* env vars > pudgy.toml > defaults",
)
OBSERVE_HELP_LINES: tuple[str, ...] = (
    "PUDGY OBSERVE (read-only) - keys",
    "",
    "  q  detach (leaves the running daemon/service untouched)",
    "  l  toggle log filter: everything <-> key events only",
    "  ?  toggle this help",
    "",
    "  Reads live telemetry from state/voice/state.json and state/voice/listen.log.",
    "  Start headless loop via `make run` or `python3 pudgy_voice.py run`.",
)
KEY_LOG_PREFIXES: tuple[str, ...] = (
    "WAKE",
    "command",
    "reply",
    "timing",
    "followup",
    "notify",
    "barge-in",
    "safety",
    "mic:",
    "run:",
    "agent",
    "chime",
    "turn failed",
    "synthesize",
    "whisper",
)


class UiLoopProto(Protocol):
    """Minimal loop interface required by the interactive dev dashboard."""

    settings: Settings
    state: LoopState
    logger: VoiceLogger

    def run(
        self,
        *,
        seconds: float | None = None,
        once: bool = False,
        stop_event: threading.Event | None = None,
    ) -> int: ...

    def terminate_mic(self) -> None: ...


class _CursesScreen(Protocol):
    def nodelay(self, flag: bool, /) -> None: ...
    def getmaxyx(self) -> tuple[int, int]: ...
    def erase(self) -> None: ...
    def addnstr(self, y: int, x: int, str_: str, n: int, /) -> None: ...
    def refresh(self) -> None: ...
    def getch(self) -> int: ...
    def clear(self) -> None: ...


def _db(level: float) -> float:
    """Amplitude (`0..1`) to dBFS, floored so an idle mic reads `-60` not `-inf`."""
    return amplitude_to_dbfs(level, floor_db=LEVEL_FLOOR_DB)


def _clip(text: str, width: int) -> str:
    """Single-line, width-bounded text (ellipsis, no control characters)."""
    cleaned = " ".join((text or "").split())
    if width <= 0:
        return ""
    if len(cleaned) <= width:
        return cleaned
    if width <= 1:
        return cleaned[:width]
    return cleaned[: width - 1] + "…"


def _fit(text: str, width: int) -> str:
    """Hard-clip and pad to exactly the terminal width (no wrapping in curses)."""
    if len(text) > width:
        text = text[:width]
    return text.ljust(width)[:width]


def _level_bar(
    level: float,
    *,
    silence_rms: float = 0.012,
    width: int = METER_WIDTH,
) -> str:
    """Meter bar with the `silence_rms` gate marked, so gain problems are obvious."""
    db = _db(level)
    frac = (db - LEVEL_FLOOR_DB) / (0.0 - LEVEL_FLOOR_DB)
    pos = int(round(max(0.0, min(1.0, frac)) * (width - 1)))
    thr = (20.0 * math.log10(silence_rms) - LEVEL_FLOOR_DB) / (0.0 - LEVEL_FLOOR_DB)
    thr_pos = int(round(max(0.0, min(1.0, thr)) * (width - 1)))
    chars = ["#"] * pos + ["."] * (width - pos)
    if 0 <= thr_pos < width:
        chars[thr_pos] = "|"
    return "".join(chars)


def _timing_lines(timings: Mapping[str, float], width: int) -> list[str]:
    """Labelled bars for one turn, in the canonical `TIMING_ORDER`."""
    if not timings:
        return []
    keys = [k for k in TIMING_ORDER if k in timings]
    keys += sorted(k for k in timings if k not in TIMING_ORDER)
    top = max(max(timings[k] for k in keys), 0.01)
    scale = 18
    out: list[str] = []
    for k in keys:
        secs = float(timings[k])
        n = max(1, int(round(secs / top * scale)))
        out.append(_fit(f"       {k:<10} {secs:6.2f}s  " + "#" * n, width))
    return out


def format_log_lines(
    entries: Sequence[tuple[float, str]],
    show_all: bool = True,
) -> list[str]:
    """Ring-buffer rows -> `'HH:MM:SS message'` (the only timestamp in the UI)."""
    out: list[str] = []
    for ts, msg in entries:
        if not show_all and not msg.startswith(KEY_LOG_PREFIXES):
            continue
        out.append(time.strftime("%H:%M:%S", time.localtime(ts)) + " " + msg)
    return out


def _uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render(
    state: LoopSnapshot,
    log_lines: Sequence[str],
    width: int = 100,
    height: int = 30,
    *,
    show_all: bool = True,
    help_on: bool = False,
    silence_rms: float = 0.012,
    wake_model_name: str = "tiny.en",
    wake_threshold: float = 0.8,
    vad_enabled: bool = True,
    vad_threshold: float = 0.5,
    title: str = "PUDGY DEV",
    help_lines: Sequence[str] = HELP_LINES,
    footer_keys: str = "q quit  l log filter  d dump  r reset meter  ? help",
) -> list[str]:
    """Pure dashboard layout: N lines, each exactly `width` characters."""
    width = max(40, int(width))
    height = max(10, int(height))
    now = state.now
    phase = state.phase.value
    dwell = now - state.phase_at
    backend = state.backend or "?"
    uptime = _uptime(now - state.started)
    wake_label = state.wake_detector or wake_model_name
    vad_label = f"{vad_threshold:.2f}" if vad_enabled else "off"
    if state.last_wake_score is not None:
        wake_row = (
            f" wake   {wake_label}"
            f"   thr {wake_threshold:.2f}"
            f"   last {state.last_wake_score:.2f}"
            f"   vad {vad_label}"
        )
    else:
        wake_row = (
            f" wake   {wake_label}"
            f"   thr {wake_threshold:.2f}"
            f"   vad {vad_label}"
            "   (lower=more sensitive)"
        )

    left = f" {title}  |  {phase}  ({dwell:.1f}s)"
    right = f"turns {state.turn}  wakes {state.wakes}  up {uptime} "
    head = _fit(left + " " * max(1, width - len(left) - len(right)) + right, width)

    body = [
        head,
        "-" * width,
        _fit(
            " input  "
            + _level_bar(state.level, silence_rms=silence_rms)
            + f" {_db(state.level):6.1f} dBFS"
            + f"   gate {20 * math.log10(silence_rms):5.1f}",
            width,
        ),
        _fit(
            f" peak   {_db(state.peak):6.1f} dBFS"
            f"   agent {state.agent or '?'}"
            f"   {backend}",
            width,
        ),
        _fit(wake_row, width),
    ]
    if state.wake_words:
        body.append(_fit(" words  " + _clip(", ".join(state.wake_words), width - 9), width))
    body.extend(
        [
            _fit(" say    " + _clip(state.transcript or "-", width - 9), width),
            _fit(" reply  " + _clip(state.reply or "-", width - 9), width),
        ]
    )
    if state.last_error:
        body.append(_fit(" error  " + _clip(state.last_error, width - 9), width))

    footer = _fit(
        f" backend {backend}"
        f"  |  wake {_clip(wake_label, 20)}"
        f"  |  {footer_keys}",
        width,
    )

    if help_on:
        help_rows = [_fit(" " + ln, width) for ln in help_lines]
        avail = max(0, height - len(body) - 1)
        out = body + help_rows[:avail]
        if len(out) < height - 1:
            out.extend([" " * width] * (height - 1 - len(out)))
        out.append(footer)
        return out[:height]

    tail = [_fit(" log" + ("" if show_all else "  [key events]"), width)]
    log_rows_needed = 4
    timing = _timing_lines(state.timings, width)
    room = height - len(body) - 1 - 1 - log_rows_needed
    timing = timing[: max(0, room)]
    log_rows = max(0, height - len(body) - 1 - len(timing) - 1)

    lines = [_fit(ln, width) for ln in list(log_lines)[-log_rows:]] if log_rows else []
    middle = timing + [" " * width] + lines

    content = body + tail + middle
    if len(content) > height - 1:
        content = content[: height - 1]
    elif len(content) < height - 1:
        content.extend([" " * width] * (height - 1 - len(content)))
    content.append(footer)
    return content[:height]


def dump_state(state: LoopSnapshot) -> str:
    """One-line JSON of the full state snapshot for the `d` key."""
    try:
        return json.dumps(state.to_dict(), sort_keys=True, default=str)
    except Exception as exc:  # never let a debug key kill the UI
        return f"state dump failed: {exc}"


class Controller:
    """Key handling + view flags, shared by the curses and ANSI loops."""

    def __init__(
        self,
        state: LoopState,
        logger: VoiceLogger,
        settings: Settings,
    ) -> None:
        self._state = state
        self._logger = logger
        self._settings = settings
        self.show_all: bool = True
        self.help_on: bool = False
        self.quit: bool = False

    def handle(self, key: str) -> None:
        if key == "q":
            self.quit = True
        elif key == "l":
            self.show_all = not self.show_all
        elif key == "?":
            self.help_on = not self.help_on
        elif key == "r":
            self._state.reset_meter()
        elif key == "d":
            self._logger.log("dev ui: state dump " + dump_state(self._state.snapshot()))

    def frame(self, width: int, height: int) -> list[str]:
        snap = self._state.snapshot()
        lines = format_log_lines(self._logger.recent_entries(), self.show_all)
        return render(
            snap,
            lines,
            width,
            height,
            show_all=self.show_all,
            help_on=self.help_on,
            silence_rms=self._settings.silence_rms,
            wake_model_name=self._settings.wake_model_name,
            wake_threshold=self._settings.wake_threshold,
            vad_enabled=self._settings.vad_enabled,
            vad_threshold=self._settings.vad_threshold,
        )


class _UiControllerProto(Protocol):
    quit: bool

    def handle(self, key: str) -> None: ...

    def frame(self, width: int, height: int) -> list[str]: ...


def tail_log_lines(
    log_path: Path,
    *,
    show_all: bool = True,
    max_bytes: int = 65536,
    max_lines: int = 200,
) -> list[str]:
    """Read and format the tail of `listen.log` for the read-only `observe` view."""
    if not log_path.is_file():
        return []
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    raw_lines = raw.splitlines()
    if size > max_bytes and raw_lines:
        raw_lines = raw_lines[1:]
    out: list[str] = []
    for line in raw_lines[-max_lines:]:
        parts = line.split(" ", 2)
        if len(parts) == 3 and len(parts[0]) == 10 and len(parts[1]) == 8:
            ts_hms, msg = parts[1], parts[2]
        else:
            ts_hms, msg = "", line
        if not show_all and not msg.startswith(KEY_LOG_PREFIXES):
            continue
        out.append(f"{ts_hms} {msg}" if ts_hms else msg)
    return out


class ObserveController:
    """Read-only dashboard controller tailing `state.json` and `listen.log`."""

    def __init__(
        self,
        settings: Settings,
        *,
        stale_seconds: float = 3.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._stale_seconds = max(0.5, float(stale_seconds))
        self._clock = clock
        self.show_all: bool = True
        self.help_on: bool = False
        self.quit: bool = False

    def handle(self, key: str) -> None:
        if key == "q":
            self.quit = True
        elif key == "l":
            self.show_all = not self.show_all
        elif key == "?":
            self.help_on = not self.help_on

    def frame(self, width: int, height: int) -> list[str]:
        now = self._clock()
        published = read_published_state(self._settings.state_json_path)
        lines = tail_log_lines(self._settings.log_path, show_all=self.show_all)

        live = (
            published is not None
            and not published.snapshot.stopping
            and (now - published.updated_at) <= self._stale_seconds
        )
        if published is not None and live:
            snap = replace(published.snapshot, now=now)
            title = f"PUDGY OBSERVE (pid {published.pid})" if published.pid else "PUDGY OBSERVE"
            silence_rms = published.silence_rms
            wake_model_name = published.wake_model_name
            wake_threshold = published.wake_threshold
            vad_enabled = published.vad_enabled
            vad_threshold = published.vad_threshold
        else:
            msg = "daemon offline - waiting for state/voice/state.json (start via make run)"
            if published is not None:
                base = published.snapshot
                snap = replace(
                    base,
                    phase=Phase.STOPPING,
                    phase_at=published.updated_at or base.phase_at,
                    level=0.0,
                    peak=0.0,
                    stopping=True,
                    last_error=base.last_error or msg,
                    now=now,
                )
                silence_rms = published.silence_rms
                wake_model_name = published.wake_model_name
                wake_threshold = published.wake_threshold
                vad_enabled = published.vad_enabled
                vad_threshold = published.vad_threshold
            else:
                snap = LoopSnapshot(
                    started=now,
                    phase=Phase.STOPPING,
                    phase_at=now,
                    level=0.0,
                    peak=0.0,
                    transcript="",
                    reply="",
                    timings={},
                    turn=0,
                    wakes=0,
                    stopping=True,
                    backend="offline",
                    device="",
                    agent=self._settings.agent_key,
                    last_error=msg,
                    now=now,
                )
                silence_rms = self._settings.silence_rms
                wake_model_name = self._settings.wake_model_name
                wake_threshold = self._settings.wake_threshold
                vad_enabled = self._settings.vad_enabled
                vad_threshold = self._settings.vad_threshold
            title = "PUDGY OBSERVE (offline)"

        return render(
            snap,
            lines,
            width,
            height,
            show_all=self.show_all,
            help_on=self.help_on,
            silence_rms=silence_rms,
            wake_model_name=wake_model_name,
            wake_threshold=wake_threshold,
            vad_enabled=vad_enabled,
            vad_threshold=vad_threshold,
            title=title,
            help_lines=OBSERVE_HELP_LINES,
            footer_keys="q detach  l log filter  ? help",
        )


def _curses_loop(stdscr: _CursesScreen, ctl: _UiControllerProto) -> int:
    import curses

    curses.curs_set(0)
    stdscr.nodelay(True)
    while not ctl.quit:
        h_raw, w_raw = stdscr.getmaxyx()
        h, w = max(10, h_raw), max(40, w_raw)
        stdscr.erase()
        for i, line in enumerate(ctl.frame(w, h)[:h]):
            with contextlib.suppress(curses.error):
                stdscr.addnstr(i, 0, line, w - 1)  # bottom-right cell: harmless, keep drawing
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("q"), 27, 3):  # q / Esc / Ctrl-C
            ctl.quit = True
        elif ch == 12:  # Ctrl-L: full repaint
            stdscr.clear()
        elif ch in (ord("l"), ord("d"), ord("r"), ord("?")):
            ctl.handle(chr(ch))
        time.sleep(0.1)
    return 0


def _read_key(timeout: float) -> str:
    """Non-blocking single key from stdin (ANSI fallback)."""
    try:
        ready, _, _ = select.select([sys.stdin], [], [], timeout)
    except Exception:
        time.sleep(timeout)
        return ""
    if not ready:
        return ""
    try:
        return sys.stdin.read(1)
    except Exception:
        return ""


@contextlib.contextmanager
def _cbreak_stdin() -> Iterator[None]:
    """Put interactive tty stdin into cbreak mode for single-keypress ANSI UI."""
    try:
        import termios
        import tty

        if not sys.stdin.isatty():
            yield
            return
        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
    except Exception:
        yield
        return
    try:
        tty.setcbreak(fd)
        yield
    finally:
        with contextlib.suppress(Exception):
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def _ansi_loop(ctl: _UiControllerProto) -> int:
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l")
    out.flush()
    try:
        with _cbreak_stdin():
            while not ctl.quit:
                size = shutil.get_terminal_size((100, 30))
                frame = ctl.frame(max(40, size.columns), max(10, size.lines))
                out.write("\x1b[H" + "\n".join(frame))
                out.flush()
                key = _read_key(0.1)
                if key in ("q", "\x1b", "\x03"):
                    ctl.quit = True
                elif key in ("l", "d", "r", "?"):
                    ctl.handle(key)
    finally:
        out.write("\x1b[?25h\x1b[?1049l")
        out.flush()
    return 0


def _ui_loop(ctl: _UiControllerProto, logger: VoiceLogger | None = None) -> int:
    """Curses when the terminal supports it, else the ANSI repaint loop."""
    term = os.environ.get("TERM", "")
    try:
        if sys.stdout.isatty() and term and term != "dumb":
            import curses

            return curses.wrapper(lambda stdscr: _curses_loop(stdscr, ctl))
    except Exception as exc:
        if logger is not None:
            logger.log(f"dev ui: curses unavailable ({exc}), ANSI fallback")
    return _ansi_loop(ctl)


def main_observe(
    settings: Settings,
    *,
    ui_runner: Callable[[_UiControllerProto, VoiceLogger | None], int] | None = None,
) -> int:
    """Attach the read-only dashboard to a running headless daemon via state.json + log."""
    ctl = ObserveController(settings)
    return (ui_runner or _ui_loop)(ctl, None)


@contextlib.contextmanager
def _mute_stderr() -> Iterator[None]:
    """Silence C-level stderr (fd 2) while the dashboard owns the terminal."""
    with contextlib.suppress(Exception):
        sys.stderr.flush()
    saved: int | None = None
    devnull: int | None = None
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
    except OSError:
        if devnull is not None:
            os.close(devnull)
        if saved is not None:
            os.close(saved)
        yield
        return
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            sys.stderr.flush()
        try:
            os.dup2(saved, 2)
        finally:
            os.close(saved)
            os.close(devnull)


def main_ui(
    loop: UiLoopProto,
    *,
    seconds: float | None = None,
    once: bool = False,
    ui_runner: Callable[[Controller, VoiceLogger], int] | None = None,
) -> int:
    """Run the voice loop on a background thread and the dev dashboard in the foreground."""
    stop = threading.Event()
    ctl = Controller(loop.state, loop.logger, loop.settings)
    runner = ui_runner or _ui_loop

    def target() -> None:
        try:
            loop.run(seconds=seconds, once=once, stop_event=stop)
        except Exception as exc:
            loop.state.set_error(f"loop crashed: {exc!r}")
            loop.logger.log(f"dev ui: loop crashed: {exc!r}")

    th = threading.Thread(target=target, daemon=True, name="voice-loop")
    loop.logger.set_console(False)
    with _mute_stderr():
        th.start()
        try:
            runner(ctl, loop.logger)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            loop.state.set_stopping(True)
            loop.state.set_phase(Phase.STOPPING)
            th.join(timeout=6)
            loop.terminate_mic()
            th.join(timeout=2)
            loop.logger.set_console(True)
    loop.logger.log("dev ui: closed (mic released)")
    return 0
