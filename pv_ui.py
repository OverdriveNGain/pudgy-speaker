#!/usr/bin/env python3
"""Interactive dev dashboard for the Pudgy voice loop (2026-12-03).

`python pudgy_voice.py` (no arguments) runs the real loop on a background
thread and paints this dashboard at ~10 fps, so a feature can be iterated on a
laptop without reading a log file after every utterance:

    state machine | live mic level vs the SILENCE_RMS gate | transcripts
    timing bars   | log tail | backend/wake model/uptime/turn count

Design rules that matter:

  * `render()` is a PURE function (state dict + log lines -> list[str]). It has
    no curses import, so the whole layout is unit-testable headless.
  * curses is stdlib and optional: a TERM without it falls back to a plain ANSI
    repaint loop, and `--headless` never imports this module at all.
  * Nothing here owns the mic. `pudgy_voice.run()` does, and it is stopped with
    a threading.Event so q/Ctrl-C releases it before the terminal is restored.
"""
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

import pudgy_voice as pv

LEVEL_FLOOR_DB = -60.0      # left edge of the meter
METER_WIDTH = 46            # characters of the input bar
LOG_TAIL_DEFAULT = 40
HELP_LINES = (
    "PUDGY DEV - keys",
    "",
    "  q  quit (stops the loop, releases the mic, restores the terminal)",
    "  l  toggle log filter: everything <-> key events only",
    "  d  dump the full state dict to listen.log",
    "  r  reset the level meter and the peak hold",
    "  ?  toggle this help",
    "",
    "  bare run = this dashboard; --headless = the server's plain loop",
    "  --mock-agent answers without the OpenClaw gateway",
    "  --backend linux|darwin, --device :default (macOS) / list",
)
# Lines worth showing when the log filter is on: the story of a turn.
KEY_LOG_PREFIXES = ("WAKE", "command", "reply", "timing", "followup",
                    "notify", "mic:", "run:", "agent", "chime", "turn failed",
                    "synthesize", "whisper")


def _db(level: float) -> float:
    """Amplitude (0..1) to dBFS, floored so an idle mic reads -60 not -inf."""
    if level <= 0:
        return LEVEL_FLOOR_DB
    return max(LEVEL_FLOOR_DB, 20.0 * math.log10(level))


def _clip(text: str, width: int) -> str:
    """Single-line, width-bounded text (ellipsis, no control characters)."""
    text = " ".join((text or "").split())
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width <= 1:
        return text[:width]
    return text[: width - 1] + "…"


def _fit(text: str, width: int) -> str:
    """Hard-clip and pad to exactly the terminal width (no wrapping in curses).

    Unlike _clip() this keeps interior spacing, which the right-aligned header
    and the log rows depend on.
    """
    if len(text) > width:
        text = text[:width]
    return text.ljust(width)[:width]


def _level_bar(level: float, width: int = METER_WIDTH) -> str:
    """Meter bar with the SILENCE_RMS gate marked, so gain problems are obvious."""
    db = _db(level)
    frac = (db - LEVEL_FLOOR_DB) / (0.0 - LEVEL_FLOOR_DB)
    pos = int(round(max(0.0, min(1.0, frac)) * (width - 1)))
    thr = (20.0 * math.log10(pv.SILENCE_RMS) - LEVEL_FLOOR_DB) \
        / (0.0 - LEVEL_FLOOR_DB)
    thr_pos = int(round(max(0.0, min(1.0, thr)) * (width - 1)))
    chars = ["#"] * pos + ["."] * (width - pos)
    if 0 <= thr_pos < width:
        chars[thr_pos] = "|"
    return "".join(chars)


def _timing_lines(timings: dict, width: int) -> list[str]:
    """Labelled bars for one turn, in the canonical TIMING_ORDER."""
    if not timings:
        return []
    keys = [k for k in pv.TIMING_ORDER if k in timings]
    keys += sorted(k for k in timings if k not in pv.TIMING_ORDER)
    top = max(max(timings[k] for k in keys), 0.01)
    scale = 18
    out = []
    for k in keys:
        secs = float(timings[k])
        n = max(1, int(round(secs / top * scale)))
        out.append(_fit(f"       {k:<10} {secs:6.2f}s  " + "#" * n, width))
    return out


def format_log_lines(entries, show_all: bool = True) -> list[str]:
    """Ring-buffer rows -> "HH:MM:SS message" (the only timestamp in the UI)."""
    out = []
    for ts, msg in entries:
        if not show_all and not msg.startswith(KEY_LOG_PREFIXES):
            continue
        out.append(time.strftime("%H:%M:%S", time.localtime(ts)) + " " + msg)
    return out


def _uptime(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def render(state: dict, log_lines, width: int = 100, height: int = 30,
           show_all: bool = True, help_on: bool = False) -> list[str]:
    """Pure dashboard layout: N lines, each exactly `width` characters.

    `state` is a LoopState.snapshot(); `log_lines` are already timestamped
    (see format_log_lines). No terminal, no curses, no I/O.
    """
    width = max(40, int(width))
    height = max(10, int(height))
    now = state.get("now") or time.time()
    phase = state.get("phase") or pv.PHASE_IDLE
    dwell = now - float(state.get("phase_at") or now)
    backend = state.get("backend") or "?"
    uptime = _uptime(now - float(state.get("started") or now))
    turn = int(state.get("turn") or 0)
    wakes = int(state.get("wakes") or 0)

    left = f" PUDGY DEV  |  {phase}  ({dwell:.1f}s)"
    right = f"turns {turn}  wakes {wakes}  up {uptime} "
    head = _fit(left + " " * max(1, width - len(left) - len(right)) + right,
                width)

    body = [
        head,
        "-" * width,
        _fit(" input  " + _level_bar(state.get("level", 0.0)) +
             f" {_db(state.get('level', 0.0)):6.1f} dBFS"
             f"   gate {20 * math.log10(pv.SILENCE_RMS):5.1f}", width),
        _fit(f" peak   {_db(state.get('peak', 0.0)):6.1f} dBFS"
             f"   agent {state.get('agent') or '?'}"
             f"   {backend}", width),
        _fit(" say    " + _clip(state.get("transcript") or "-", width - 9),
             width),
        _fit(" reply  " + _clip(state.get("reply") or "-", width - 9), width),
    ]

    tail = [
        _fit(" log" + ("" if show_all else "  [key events]"), width),
    ]
    log_rows_needed = 4
    timing = _timing_lines(state.get("timings") or {}, width)
    room = height - len(body) - 1 - 1 - log_rows_needed
    timing = timing[: max(0, room)]
    log_rows = height - len(body) - 1 - len(timing) - 1
    if log_rows < 0:
        log_rows = 0

    footer = _fit(
        " backend " + backend +
        "  |  wake " + pv.WAKE_MODEL_NAME +
        "  |  q quit  l log filter  d dump  r reset meter  ? help", width)

    if help_on:
        middle = [_fit(" " + ln, width) for ln in HELP_LINES]
    else:
        lines = [_fit(ln, width) for ln in list(log_lines)[-log_rows:]] \
            if log_rows else []
        middle = timing + [" " * width] + lines
    out = body + tail + middle + [footer]
    # Pad / clip to exactly `height` rows, keeping the footer at the bottom.
    if len(out) < height:
        out = out[:-1] + [" " * width] * (height - len(out)) + out[-1:]
    return out[:height]


def dump_state(state: dict) -> str:
    """One-line JSON of the full state dict for the `d` key."""
    try:
        return json.dumps(state, sort_keys=True, default=str)
    except Exception as exc:      # never let a debug key kill the UI
        return f"state dump failed: {exc}"


class Controller:
    """Key handling + view flags, shared by the curses and ANSI loops."""

    def __init__(self) -> None:
        self.show_all = True
        self.help_on = False
        self.quit = False

    def handle(self, key: str) -> None:
        if key == "q":
            self.quit = True
        elif key == "l":
            self.show_all = not self.show_all
        elif key == "?":
            self.help_on = not self.help_on
        elif key == "r":
            pv.STATE.reset_meter()
        elif key == "d":
            pv.log("dev ui: state dump " + dump_state(pv.STATE.snapshot()))

    def frame(self, width: int, height: int) -> list[str]:
        state = pv.STATE.snapshot()
        lines = format_log_lines(list(pv.LOG_RING), self.show_all)
        return render(state, lines, width, height,
                      show_all=self.show_all, help_on=self.help_on)


def _curses_loop(stdscr) -> int:
    import curses
    curses.curs_set(0)
    stdscr.nodelay(True)
    ctl = Controller()
    while not ctl.quit:
        size = stdscr.getmaxyx()
        h, w = max(10, size[0]), max(40, size[1])
        stdscr.erase()
        for i, line in enumerate(ctl.frame(w, h)[:h]):
            try:
                stdscr.addnstr(i, 0, line, w - 1)
            except curses.error:
                pass      # bottom-right cell: harmless, keep drawing
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("q"), 27, 3):      # q / Esc / Ctrl-C
            ctl.quit = True
        elif ch == 12:                  # Ctrl-L: full repaint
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


def _ansi_loop() -> int:
    ctl = Controller()
    out = sys.stdout
    out.write("\x1b[?1049h\x1b[?25l")
    out.flush()
    try:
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


def _ui_loop() -> int:
    """Curses when the terminal supports it, else the ANSI repaint loop."""
    term = os.environ.get("TERM", "")
    try:
        if sys.stdout.isatty() and term and term != "dumb":
            import curses
            return curses.wrapper(_curses_loop)
    except Exception as exc:
        pv.log(f"dev ui: curses unavailable ({exc}), ANSI fallback")
    return _ansi_loop()


@contextlib.contextmanager
def _mute_stderr():
    """Silence C-level stderr (fd 2) while the dashboard owns the terminal."""
    try:
        sys.stderr.flush()
    except Exception:
        pass
    saved = None
    devnull = None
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
        try:
            sys.stderr.flush()
        except Exception:
            pass
        try:
            os.dup2(saved, 2)
        finally:
            os.close(saved)
            os.close(devnull)


def main_ui(seconds: float | None = None, once: bool = False) -> int:
    """Loop on a background thread + dashboard on this one (2026-12-03)."""
    stop = threading.Event()

    def target() -> None:
        try:
            pv.run(seconds, once, stop_event=stop)
        except Exception as exc:
            pv.STATE.set_error(f"loop crashed: {exc!r}")
            pv.log(f"dev ui: loop crashed: {exc!r}")

    th = threading.Thread(target=target, daemon=True, name="voice-loop")
    pv.set_console_log(False)      # the dashboard owns the terminal now
    with _mute_stderr():
        th.start()
        try:
            _ui_loop()
        except KeyboardInterrupt:
            pass
        finally:
            # Terminal is restored by curses.wrapper / _ansi_loop before this runs;
            # the loop is stopped here so the mic is released whatever the exit was.
            stop.set()
            pv.STATE.set_phase(pv.PHASE_STOPPING)
            th.join(timeout=6)
            pv.terminate_mic()
            th.join(timeout=2)
            pv.set_console_log(True)
    pv.log("dev ui: closed (mic released)")
    return 0
