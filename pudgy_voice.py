#!/usr/bin/env python3
"""Pudgy local voice loop for the EMEET OfficeCore M1A speakerphone.

Flow (all local except the DeepSeek TTS fallback):
  mic (background reader thread, rolling buffer)
    -> level gate cuts a speech segment on 0.35s of silence
    -> whisper tiny.en decides "is this a wake phrase"
    -> ascending chime  -> capture the command
    -> ack chime *while* `openclaw agent --session-key ... --json` runs
    -> piper TTS out (always after the ack has finished)
    -> if the reply invites an answer: 4s follow-up window (no wake word needed)
       closing silently with the descending chime.

Every turn ends with one `timing: close=... wake=... chime=... cmd=...
cmd_dec=... ack=... agent=... tts=... play=...` line in the log (2026-12-02),
so the next latency change is measurable instead of argued about.

Every ALSA call runs through `sg audio -c ...` (the unit needs no Group=audio).

Usage:
  pudgy_voice.py                     # interactive dev dashboard (laptop)
  pudgy_voice.py --headless          # plain loop (the server unit's mode)
  pudgy_voice.py run                 # alias for --headless
  pudgy_voice.py run --once          # one wake->reply cycle, bounded by --seconds
  pudgy_voice.py record --seconds 4  # mic level + transcript check
  pudgy_voice.py say "text"          # TTS out only
  pudgy_voice.py chime               # regenerate + play the chimes

Audio goes through pv_backends (Linux ALSA via `sg audio`, macOS
avfoundation/afplay), so the same loop runs on the server and a MacBook.
"""
from __future__ import annotations

import argparse
import array
import difflib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import traceback
import threading
import time
import wave
from collections import deque
from typing import NamedTuple

import pv_backends
from pv_backends import BackendError

# Everything runtime lives inside this repo; `state/` is gitignored.
REPO = os.path.dirname(os.path.abspath(__file__))
STATE_DIR = os.path.join(REPO, "state", "voice")
# The one external dependency: nest_say.py (Tagalog detect/translate + DeepSeek
# TTS fallback) still lives in the main OpenClaw workspace scripts dir.
WS = os.path.expanduser("~/.openclaw/workspace")
LOG = os.path.join(STATE_DIR, "listen.log")
CHIME_UP = os.path.join(STATE_DIR, "chime-up.wav")
CHIME_DOWN = os.path.join(STATE_DIR, "chime-down.wav")
CHIME_ACK = os.path.join(STATE_DIR, "chime-ack.wav")
CHIME_VER = "v5-ack"     # bump whenever a chime recipe changes
CHIME_VOLUME = 0.6          # -4.5 dB, Jeremy 2026-12-02: 20% perceived quieter
CARD = "hw:1,0"
WAKE_MODEL_NAME = "tiny.en"   # wake check (fast)
CMD_MODEL_NAME = "base.en"   # command transcription (accurate)
RATE = 16000
PIPER = os.path.join(STATE_DIR, "piper", "en_US-ryan-medium.onnx")
CHUNK = 4000          # 125 ms of 16k mono s16

# The grammar-restricted recognizer maps ANY speech onto the closest allowed
# phrase ("okay google" -> 'okay [unk]'), which caused constant false wakes.
# So a grammar hit is only a CANDIDATE: the last few seconds are re-transcribed
# with the free (unrestricted) recognizer and must contain one of these tokens.
WAKE_VERIFY = ("pudgy", "pudgie", "pudge", "pudgi", "budgy", "budgie",
               "paji", "pajee", "pajima", "pujee", "pudguru", "pudgee",
               "pud you", "pud u", "put your", "puddy", "puddi", "budge",
               "fudgy", "fudge", "budget", "pudg", "pooja", "puggy")
# whisper hears "pudgy" as all sorts of things on a far-field mic (fudgy,
# budget, pudge). Accept close phonetic matches, but only next to a wake
# prefix, so background chatter does not fire the chime.
WAKE_PREFIX = ("hey", "hay", "hi", "okay", "ok", "okey", "yo")


def looks_like_wake_name(word: str) -> bool:
    """True when a word is (or sounds enough like) the wake name.

    Shared by is_wake() and strip_wake() so the two can never drift apart.
    """
    if word in WAKE_VERIFY:
        return True
    if len(word) < 4:
        return False
    return any(difflib.SequenceMatcher(None, word, target).ratio() >= 0.66
               for target in ("pudgy", "pudge"))


def is_wake(text: str, allow_bare: bool = False) -> bool:
    """True when a transcript is addressed to Pudgy.

    Two acceptance paths (Jeremy 2026-12-03, review P0-1):
      * prefix + name, e.g. "hey pudgy", "okay budgie" -- unchanged.
      * name only, and ONLY when `allow_bare` is set and there is real speech
        after the name: "Pudgy, remind me to call the dentist" is a natural way
        to talk to it, while a bare "Pudgy", "Hey Pudgy" or "Pudgy?" carries no
        command and stays rejected (that is also what background chatter
        sounds like). run() passes allow_bare=True for the level-segment wake
        check only; default False keeps every existing caller/test identical.
    """
    words = re.findall(r"[a-z']+", text.lower())
    if any(w in WAKE_PREFIX for w in words) \
            and any(looks_like_wake_name(w) for w in words):
        return True
    if not allow_bare:
        return False
    if not any(looks_like_wake_name(w) for w in words):
        return False
    # Word-count rule only: the audio duration after the name is not known here.
    return len(strip_wake(text).split()) >= 2
AGENT_KEY = os.environ.get("PUDGY_AGENT_SESSION", "agent:main:voice")

SILENCE_RMS = 0.012     # ~ -38 dBFS
CMD_MIN_SPEECH = 0.35   # seconds of speech before a command counts
CMD_MAX = 12.0
# 2.0s was very conservative (Alexa-class endpointing is ~0.6-1.0s). The gate
# decodes at CMD_END_SILENCE and, when the transcript looks unfinished, holds
# open up to CMD_END_SILENCE_MAX and re-decodes once (Jeremy 2026-12-02).
CMD_END_SILENCE = 1.2
CMD_END_SILENCE_MAX = 2.8
# 2026-12-03 (review P0-2): with a confirmed wake and nothing said at all, the
# gate used to hold the mic for 6s before giving up, which reads as frozen
# hardware (Jeremy: the device looked dead). 2.0s is the ceiling for "nothing
# said"; the softer "started but trailed off" case is already covered by
# FOLLOWUP_WINDOW.
CMD_EMPTY_MAX = 2.0
# NB: both silence constants are compared against a counter that grows in whole
# CHUNK steps (0.125s), so the *effective* cut is the first multiple of 0.125 at
# or above the constant: 0.35 -> 0.375s, 0.30 -> 0.375s, 0.25 -> 0.250s.
SEG_END_SILENCE = 0.35   # silence that ends a speech segment (was 0.55)
FOLLOWUP_WINDOW = 4.0    # Jeremy 2026-12-02: 4s to start a follow-up turn
# 2026-12-03: rc recorded for the follow-up cue when chime() itself raised (a
# player failure still opens the window; the cue is a nicety, the turn is not).
FUP_CHIME_RC_FAIL = -1
WAKE_COOLDOWN = 2.0
SENTENCE_GAP = 0.30      # silence between spoken sentences (Jeremy 2026-12-02)
PREROLL_SECONDS = 0.30   # audio kept before the level trigger
BUFFER_SECONDS = 45.0    # rolling mic buffer (transcribe/chime windows live here)
LOG_MAX_BYTES = 5 * 1024 * 1024   # rotate listen.log once it passes this

# Words a command cannot plausibly end on: hearing one means whisper only got
# part of the sentence (usually because the user paused mid-phrase).
INCOMPLETE_TAIL = frozenset((
    "a", "an", "the", "to", "for", "with", "my", "your", "of", "in", "on",
    "at", "and", "but", "or", "so", "because", "if", "when", "then", "than",
    "from", "about", "is", "are", "was", "were", "do", "does", "did", "can",
    "could", "would", "should", "that", "this", "please", "just",
))

# Reply-text heuristic (Jeremy 2026-12-02, option 5a) deciding whether Pudgy's
# answer invites another spoken turn without the wake word.
FOLLOWUP_PHRASES = (
    "would you like", "do you want", "did you mean", "should i", "shall i",
    "want me to", "anything else", "let me know", "tell me", "say the word",
    "what time", "which one", "how many", "what else", "go ahead",
    "can you tell me", "what should", "when should",
)


def log(msg: str) -> None:
    """Append to the log, rotating once it grows past LOG_MAX_BYTES."""
    os.makedirs(STATE_DIR, exist_ok=True)
    stamp = time.strftime('%Y-%m-%d %H:%M:%S')
    line = f"{stamp} {msg}"
    if _LOG_TO_STDOUT:
        print(line, flush=True)
    # In-memory tail for the dev dashboard (2026-12-03): the timestamp is kept
    # OUT of the message so the UI never renders a double-stamped line.
    LOG_RING.append((time.time(), msg))
    try:
        if os.path.getsize(LOG) > LOG_MAX_BYTES:
            os.replace(LOG, LOG + ".1")
    except OSError:
        pass
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def set_console_log(enabled: bool) -> None:
    """Mute the stdout echo while the dashboard owns the terminal (2026-12-03).

    The file log and the in-memory ring keep working either way; only the
    console copy is suppressed, otherwise every log line would be painted
    straight over the curses screen from the loop thread.
    """
    global _LOG_TO_STDOUT
    _LOG_TO_STDOUT = bool(enabled)


# --- loop state for the dev dashboard (2026-12-03) ---------------------------
# One small thread-safe object the loop writes and the dashboard reads. It is
# always updated, even in headless mode: the cost is a lock and a few floats,
# and it means `--headless` and the UI can never disagree about what happened.
LOG_RING_MAX = 400
LOG_RING: deque[tuple[float, str]] = deque(maxlen=LOG_RING_MAX)
# True by default: the server path keeps echoing to stdout exactly as before.
_LOG_TO_STDOUT = True

PHASE_IDLE = "idle"
PHASE_WAKE = "wake heard"
PHASE_CAPTURE = "capturing"
PHASE_THINK = "thinking"
PHASE_SPEAK = "speaking"
PHASE_FOLLOWUP = "followup window"
PHASE_CANCELLED = "cancelled"
PHASE_STOPPING = "stopping"
PHASE_ORDER = (PHASE_IDLE, PHASE_WAKE, PHASE_CAPTURE, PHASE_THINK,
               PHASE_SPEAK, PHASE_FOLLOWUP, PHASE_CANCELLED, PHASE_STOPPING)
# Meter peak decay per audio chunk, so a loud syllable leaves a visible tail
# instead of a one-frame flicker.
LEVEL_DECAY = 0.90


class LoopState:
    """What the loop is doing right now; safe to read from another thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started = time.time()
        self.phase = PHASE_IDLE
        self.phase_at = time.time()
        self.level = 0.0        # last chunk peak, 0..1
        self.peak = 0.0         # decaying peak hold, 0..1
        self.transcript = ""
        self.reply = ""
        self.timings: dict[str, float] = {}
        self.turn = 0
        self.wakes = 0
        self.stopping = False
        self.backend = ""
        self.device = ""
        self.agent = AGENT_KEY
        self.last_error = ""

    def set_phase(self, phase: str) -> None:
        with self._lock:
            if phase != self.phase:
                self.phase = phase
                self.phase_at = time.time()

    def observe_level(self, level: float) -> None:
        """One mic chunk goes by: update the meter and decay the peak hold."""
        with self._lock:
            self.level = level
            self.peak = max(level, self.peak * LEVEL_DECAY)

    def reset_meter(self) -> None:
        with self._lock:
            self.level = 0.0
            self.peak = 0.0

    def set_transcript(self, text: str) -> None:
        with self._lock:
            self.transcript = text or ""

    def set_reply(self, text: str, timings: dict[str, float] | None = None) -> None:
        with self._lock:
            self.reply = text or ""
            if timings is not None:
                self.timings = dict(timings)
            self.turn += 1

    def set_timings(self, timings: dict[str, float] | None) -> None:
        with self._lock:
            self.timings = dict(timings or {})

    def count_wake(self) -> None:
        with self._lock:
            self.wakes += 1

    def set_backend(self, label: str) -> None:
        with self._lock:
            self.backend = label

    def set_error(self, text: str) -> None:
        with self._lock:
            self.last_error = text or ""

    def snapshot(self) -> dict:
        """A plain dict copy (the dashboard never holds the lock while drawing)."""
        with self._lock:
            return {
                "started": self.started,
                "phase": self.phase,
                "phase_at": self.phase_at,
                "level": self.level,
                "peak": self.peak,
                "transcript": self.transcript,
                "reply": self.reply,
                "timings": dict(self.timings),
                "turn": self.turn,
                "wakes": self.wakes,
                "stopping": self.stopping,
                "backend": self.backend,
                "device": self.device,
                "agent": self.agent,
                "last_error": self.last_error,
                "now": time.time(),
            }


STATE = LoopState()


# The audio seam (2026-12-03). Every ALSA/sg/avfoundation literal lives in
# pv_backends.py; the tests override BACKEND so no device is ever touched.
BACKEND: pv_backends.AudioBackend = pv_backends.get_backend("linux")


def set_backend(backend: pv_backends.AudioBackend) -> pv_backends.AudioBackend:
    """Install the active audio backend (called once from main())."""
    global BACKEND
    BACKEND = backend
    return backend


_MIC_PROC: subprocess.Popen | None = None


def open_mic() -> subprocess.Popen:
    """Start the platform capture process (raw s16le mono 16k on stdout)."""
    global _MIC_PROC
    _MIC_PROC = BACKEND.capture_proc()
    return _MIC_PROC


def terminate_mic() -> None:
    """Kill the capture process if it is still alive (UI shutdown path)."""
    proc = _MIC_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass


class MicBuffer:
    """Continuous mic reader thread with a rolling absolute-offset buffer.

    Jeremy 2026-12-02: the old loop read the mic inline, so every whisper
    transcription and every chime/TTS playback blocked it and ALSA dropped the
    audio in between -- you said "hey pudgy", heard the chime, and the command
    you spoke in the gap was gone ("command: speech=0.0s"). Now a thread always
    drains the mic and everything stays addressable by absolute byte offset, so
    speech that lands mid-transcription can still be recovered as the command.
    """

    def __init__(self, proc: subprocess.Popen,
                 keep_seconds: float = BUFFER_SECONDS):
        self.proc = proc
        self.keep = int(RATE * 2 * keep_seconds)
        self.chunks: deque[tuple[int, bytes]] = deque()
        self.end = 0            # absolute offset one past the newest byte
        self.cond = threading.Condition()
        self.stopped = False
        self.dead = False       # True once arecord exits (mic gone)
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "MicBuffer":
        self.thread.start()
        return self

    def _push(self, data: bytes) -> None:
        """Append one audio frame to the rolling buffer and update the meter."""
        with self.cond:
            self.chunks.append((self.end, data))
            self.end += len(data)
            while self.chunks and self.end - self.chunks[0][0] > self.keep:
                self.chunks.popleft()
            self.cond.notify_all()
        # Every mic chunk passes through here, so this is the one place the
        # dev dashboard's level meter can be fed without extra piping.
        STATE.observe_level(_level(data))

    def _run(self) -> None:
        pending = bytearray()
        while not self.stopped:
            data = self.proc.stdout.read(CHUNK - len(pending))
            if not data:
                if pending:
                    self._push(bytes(pending))
                    pending.clear()
                if self.proc.poll() is not None:
                    # arecord died: without this the loop would spin forever
                    # "active" but deaf. Mark it so run() can exit and let
                    # systemd (Restart=always) bring the mic back.
                    self.dead = True
                    with self.cond:
                        self.cond.notify_all()
                    log(f"mic: arecord exited (rc={self.proc.returncode})")
                    return
                time.sleep(0.05)
                continue
            pending.extend(data)
            while len(pending) >= CHUNK:
                chunk = bytes(pending[:CHUNK])
                del pending[:CHUNK]
                self._push(chunk)

    def mark(self) -> int:
        """Absolute offset of the newest buffered byte (a 'now' cursor)."""
        with self.cond:
            return self.end

    def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
        """Chunk pairs newer than cursor, trimmed so the first one starts at it."""
        with self.cond:
            out = [(o, d) for (o, d) in self.chunks if o + len(d) > cursor]
        if not out:
            return []
        first_off, first_data = out[0]
        skip = max(0, cursor - first_off)
        if skip:
            out[0] = (cursor, first_data[skip:])
        return out

    def blob(self, start: int, end: int | None = None) -> bytes:
        """Buffered audio between two absolute offsets (clipped to what is held)."""
        with self.cond:
            chunks = list(self.chunks)
        buf = bytearray()
        for off, data in chunks:
            if off + len(data) <= start:
                continue
            if end is not None and off >= end:
                break
            a = max(0, start - off)
            b = len(data) if end is None else min(len(data), end - off)
            if b > a:
                buf += data[a:b]
        return bytes(buf)

    def wait(self, cursor: int, timeout: float = 0.25) -> None:
        """Block briefly until audio newer than cursor arrives."""
        with self.cond:
            if self.end <= cursor:
                self.cond.wait(timeout)

    def stop(self) -> None:
        self.stopped = True


def play(path: str, volume: float = 1.0, raw: bool = True) -> int:
    """Play a wav/mp3 through the active backend. Returns the exit code.

    Note: very short clips can be swallowed by the hw: device because the
    buffer is not drained before close, so short sounds (chimes) are
    rendered at 48k stereo and played directly, which drains properly.

    raw=False forces the converted path instead (used by the chime; Jeremy
    2026-12-02: the direct path was not reliably audible on the M1A while the
    ffmpeg path always is). On macOS this is afplay (with a gain pass when
    volume != 1.0); see pv_backends.DarwinBackend.
    """
    return BACKEND.play(path, volume, raw)


def ensure_chime(direction: str = "up") -> str:
    """Render (once) and return the wake/reply chimes as 48k stereo wavs.

    up   = ascending double ding (1046 then 1568 Hz, 1.3s): wake confirmed.
    down = short descending pair (1568 then 1046 Hz, 0.58s): a listening window
           closed with nobody talking, i.e. the request was cancelled.
    ack  = first note of `up` (1046 Hz) played twice, no pitch change: replaces
           the old spoken fillers ("Okay, hold on") before every reply.

    Jeremy 2026-12-02: chime playback is 20% quieter (CHIME_VOLUME, -4.5 dB) and
    the descending tone marks a cancelled request, not the end of a captured
    prompt, and the ack chime replaced the spoken fillers entirely (2026-12-02). Bump CHIME_VER when a recipe changes
    so the cached wav regenerates.
    """
    path = {"down": CHIME_DOWN, "ack": CHIME_ACK}.get(direction, CHIME_UP)
    ver_file = path + ".version"
    need = True
    try:
        with open(ver_file) as f:
            need = f.read().strip() != CHIME_VER
    except OSError:
        need = True
    if not need:
        # A matching version file is not enough: the wav itself may have been
        # deleted (e.g. by the `chime` subcommand") or truncated, so treat a
        # missing/bad file as "needs render" too.
        if not os.path.exists(path):
            need = True
        else:
            try:
                with wave.open(path) as w:
                    need = not (w.getframerate() == 48000
                                and w.getnchannels() == 2)
            except Exception:
                need = True
    if need:
        os.makedirs(STATE_DIR, exist_ok=True)
        if direction == "ack":
            # First note of the ascending chime (1046 Hz) played twice, no pitch
            # change, same 0.70s spacing as the chime's own notes.
            cmd = (
                'ffmpeg -hide_banner -loglevel error '
                '-f lavfi -i "sine=frequency=1046:duration=0.18" '
                '-f lavfi -i "anullsrc=r=48000:cl=stereo" '
                '-filter_complex "[0]volume=6.0,asplit=2[a][b];'
                '[a]adelay=0|0[aa];[b]adelay=700|700[bb];'
                '[aa][bb]amix=inputs=2:duration=longest:dropout_transition=0,'
                'volume=1.4,apad=pad_dur=0.15[aout]" '
                '-map "[aout]" -t 1.0 -ar 48000 -ac 2 -c:a pcm_s16le '
                f'-y {path}'
            )
        elif direction == "down":
            cmd = (
                'ffmpeg -hide_banner -loglevel error '
                '-f lavfi -i "sine=frequency=1568:duration=0.16" '
                '-f lavfi -i "sine=frequency=1046:duration=0.20" '
                '-f lavfi -i "anullsrc=r=48000:cl=stereo" '
                '-filter_complex "[0][1]concat=n=2:v=0:a=1,volume=6.0,'
                'volume=1.1,apad=pad_dur=0.22[aout]" '
                '-map "[aout]" -t 0.62 -ar 48000 -ac 2 -c:a pcm_s16le '
                f'-y {path}'
            )
        else:
            cmd = (
                'ffmpeg -hide_banner -loglevel error '
                '-f lavfi -i "sine=frequency=1046:duration=0.18" '
                '-f lavfi -i "sine=frequency=1568:duration=0.22" '
                '-f lavfi -i "anullsrc=r=48000:cl=stereo" '
                '-filter_complex "[0][1]concat=n=2:v=0:a=1,volume=6.0,asplit=2[a][b];'
                '[a]adelay=0|0[aa];[b]adelay=700|700[bb];'
                '[aa][bb]amix=inputs=2:duration=longest:dropout_transition=0,'
                'volume=1.4,apad=pad_dur=0.25[aout]" '
                '-map "[aout]" -t 1.3 -ar 48000 -ac 2 -c:a pcm_s16le '
                f'-y {path}'
            )
        subprocess.run(cmd, shell=True, check=True)
        try:
            with open(ver_file, "w") as f:
                f.write(CHIME_VER + "\n")
        except OSError:
            pass
    return path


def chime(direction: str = "up") -> int:
    """Play a chime at the user-facing volume. Returns the player exit code."""
    return play(ensure_chime(direction), volume=CHIME_VOLUME, raw=False)


def needs_more_speech(text: str) -> bool:
    """True when a command transcript looks cut off (Jeremy 2026-12-02).

    Used by the endpoint guard: `CMD_END_SILENCE` dropped 2.0 -> 1.2s, so at the
    gate the transcript is checked for an implausible ending -- a dangling
    connector/stopword ("set a timer for") or a trailing comma/hyphen. Empty
    text is NOT incomplete: there is nothing to salvage, and holding the mic
    open on room noise would only add latency.
    """
    t = (text or "").strip()
    if not t:
        return False
    if t[-1] in ",-":
        return True
    words = re.findall(r"[a-z']+", t.lower())
    return bool(words) and words[-1] in INCOMPLETE_TAIL


def needs_followup(text: str) -> bool:
    """True when Pudgy's reply invites another spoken turn (Jeremy 2026-12-02).

    Heuristic only, no extra model call: a question mark, or a phrase that asks
    the user for something, opens the 4s follow-up window. Closing statements
    like "Reminder set for noon" do not.
    """
    t = (text or "").strip().lower()
    if not t:
        return False
    if "?" in t[-120:]:
        return True
    return any(p in t for p in FOLLOWUP_PHRASES)


# "fup_chime" sits right after "play": both are pure speaker time on the same
# turn (the follow-up cue is played as the reply audio ends). 2026-12-03.
TIMING_ORDER = ("close", "wake", "chime", "cmd", "cmd_dec", "ack", "agent",
                "overlap", "tts", "play", "fup_chime")


def fmt_timing(parts: dict[str, float], tag: str = "") -> str:
    """One terse timing line, e.g. `timing: close=0.35 wake=0.31 chime=1.30`.

    Known keys keep a fixed order so consecutive turns can be diffed by eye;
    unknown keys are appended alphabetically. Seconds, two decimals.
    """
    known = [k for k in TIMING_ORDER if k in parts]
    extra = sorted(k for k in parts if k not in TIMING_ORDER)
    body = " ".join(f"{k}={parts[k]:.2f}" for k in known + extra)
    return f"timing{tag}: {body}".rstrip()


def piper_wav(text: str, out_wav: str) -> bool:
    """Local US-English TTS (piper). Returns False if unavailable."""
    exe = shutil.which("piper") or os.path.expanduser("~/.local/bin/piper")
    if not os.path.exists(exe) or not os.path.exists(PIPER):
        return False
    try:
        res = subprocess.run([exe, "--model", PIPER, "--output_file", out_wav],
                             input=text.encode(), capture_output=True, timeout=120)
    except Exception:
        return False
    return res.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000


def split_sentences(text: str) -> list[str]:
    """Split a spoken reply on . ! ? boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def _silence_wav(path: str, seconds: float, rate: int) -> bool:
    try:
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"\x00\x00" * int(rate * seconds))
    except Exception:
        return False
    return True


def synthesize(text: str, out_wav: str) -> bool:
    """Render text to one wav with an audible gap between sentences.

    Jeremy 2026-12-02: piper leaves only ~0.12s between sentences, which made
    replies sound like one rushed run-on line. Each sentence is rendered on its
    own and joined with SENTENCE_GAP seconds of real silence instead.
    """
    parts = split_sentences(text)
    if len(parts) <= 1:
        return piper_wav(text, out_wav)
    tmp = os.path.join(STATE_DIR, "parts")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        os.makedirs(tmp, exist_ok=True)
        files: list[str] = []
        gap = os.path.join(tmp, "gap.wav")
        for i, part in enumerate(parts):
            piece = os.path.join(tmp, f"p{i}.wav")
            if not piper_wav(part, piece):
                return piper_wav(text, out_wav)
            if i == 0:
                with wave.open(piece) as w:
                    rate = w.getframerate()
                if not _silence_wav(gap, SENTENCE_GAP, rate):
                    return piper_wav(text, out_wav)
            files.append(piece)
            if i < len(parts) - 1:
                files.append(gap)
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as fh:
            for f in files:
                fh.write(f"file '{f}'\n")
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "concat",
             "-safe", "0", "-i", lst, "-c", "copy", "-y", out_wav])
        ok = res.returncode == 0 and os.path.getsize(out_wav) > 1000
        log(f"synthesize: {len(parts)} sentences, gap={SENTENCE_GAP}s, ok={ok}")
        return ok
    except Exception as exc:
        log(f"synthesize failed ({exc}), single-pass fallback")
        return piper_wav(text, out_wav)


def speak(text: str, timing: dict[str, float] | None = None) -> None:
    """English-only out: piper (neutral US accent), DeepSeek TTS as fallback.

    `timing` (optional) collects the render ("tts", up to the first audio) and
    playback ("play") seconds for the per-turn timing line.
    """
    os.makedirs(STATE_DIR, exist_ok=True)
    STATE.set_phase(PHASE_SPEAK)
    spoken = text
    sys.path.insert(0, os.path.join(WS, "scripts"))
    t_render = time.perf_counter()
    try:
        import nest_say
        if nest_say.looks_tagalog(spoken):
            spoken = nest_say.translate_to_english(spoken) or spoken
            log(f"spoken (translated): {spoken[:120]!r}")
    except Exception as exc:
        log(f"translate skipped: {exc}")
    wav = os.path.join(STATE_DIR, "tts.wav")
    if synthesize(spoken, wav):
        if timing is not None:
            timing["tts"] = time.perf_counter() - t_render
        t_play = time.perf_counter()
        play(wav)
        if timing is not None:
            timing["play"] = time.perf_counter() - t_play
        return
    sys.path.insert(0, os.path.join(WS, "scripts"))
    import nest_say
    os.makedirs(nest_say.MEDIA_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    wav = os.path.join(nest_say.MEDIA_DIR, f"m1a-{stamp}.wav")
    mp3 = os.path.join(nest_say.MEDIA_DIR, f"m1a-{stamp}.mp3")
    spoken = nest_say.normalize_for_tts(spoken)
    if nest_say.looks_tagalog(spoken):
        spoken = nest_say.translate_to_english(spoken)
    nest_say.tts(spoken, "tide", wav)
    nest_say.to_mp3(wav, mp3)
    if timing is not None:
        timing["tts"] = time.perf_counter() - t_render
    t_play = time.perf_counter()
    play(mp3)
    if timing is not None:
        timing["play"] = time.perf_counter() - t_play
    for p in (wav, mp3):
        try:
            os.unlink(p)
        except OSError:
            pass


def ask_with_ack(text: str, timing: dict[str, float] | None = None) -> str:
    """Ask the agent *while* the ack chime plays (Jeremy 2026-12-02).

    The ack used to play to completion (~1.0s) before `ask_agent()` was even
    started, so it was pure added latency on every round. Now the agent call
    runs in a thread and the chime plays in the foreground; both must finish
    before the caller speaks, so the ack is still always heard before any TTS.

    `timing` collects "ack", "agent" and "overlap" (the part that was hidden)
    for the per-turn timing line.
    """
    box: dict[str, object] = {}
    STATE.set_phase(PHASE_THINK)

    def work() -> None:
        t = time.perf_counter()
        try:
            box["reply"] = ask_agent(text)
        except BaseException as exc:      # re-raised in the caller's thread
            box["error"] = exc
        finally:
            box["agent"] = time.perf_counter() - t

    th = threading.Thread(target=work, daemon=True, name="agent-call")
    th.start()
    t_ch = time.perf_counter()
    rc = chime("ack")
    ack_s = time.perf_counter() - t_ch
    th.join()
    log(f"ack played (rc={rc}, {int(ack_s * 1000)}ms)")
    err = box.get("error")
    if err is not None:
        raise err  # type: ignore[misc]
    if timing is not None:
        agent_s = float(box.get("agent", 0.0))  # type: ignore[arg-type]
        timing["ack"] = ack_s
        timing["agent"] = agent_s
        timing["overlap"] = min(ack_s, agent_s)
    return str(box.get("reply") or "")


# Agent command template (2026-12-03): `--agent-cmd` overrides it so a MacBook
# can point at a different binary/session while developing the UI. {session}
# and {message} are substituted per call and the whole thing is shlex-split, so
# a --message value with spaces still arrives as ONE argv token.
AGENT_CMD = ("openclaw agent --session-key {session} "
             "--message {message} --json")
# --mock-agent reply: deterministic, no gateway, no network (dev on a laptop).
MOCK_AGENT_REPLY = ("Mock agent online. This is a canned development reply, "
                    "served without contacting the OpenClaw gateway.")

_AGENT_CMD_TEMPLATE = AGENT_CMD
_MOCK_AGENT = False
_MOCK_AGENT_LOGGED = False


def configure_agent(template: str | None = None,
                    mock: bool = False) -> None:
    """Select the agent command / mock mode (called once from main())."""
    global _AGENT_CMD_TEMPLATE, _MOCK_AGENT
    if template:
        _AGENT_CMD_TEMPLATE = template
    _MOCK_AGENT = bool(mock)


def agent_argv(prompt: str, template: str | None = None,
               session: str | None = None) -> list[str]:
    """Expand the agent command template into an argv list."""
    tpl = template or _AGENT_CMD_TEMPLATE
    key = session or AGENT_KEY
    argv: list[str] = []
    for tok in shlex.split(tpl):
        tok = tok.replace("{session}", key)
        if "{message}" in tok:
            tok = tok.replace("{message}", prompt)
        argv.append(tok)
    return argv


def ask_agent(text: str, timeout: float = 180.0) -> str:
    global _MOCK_AGENT_LOGGED
    prompt = (
        f"{text}\n\n"
        "[voice device: reply in ENGLISH only, plain text, max 2 short sentences, "
        "no markdown, no emoji, this is read aloud by TTS]"
    )
    if _MOCK_AGENT:
        if not _MOCK_AGENT_LOGGED:
            _MOCK_AGENT_LOGGED = True
            log("agent: MOCK MODE active -- replies are canned, the OpenClaw "
                "gateway is NOT contacted (--mock-agent)")
        log(f"agent (mock): {text[:120]!r}")
        return MOCK_AGENT_REPLY
    cmd = agent_argv(prompt)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "Sorry, that took too long."
    out = res.stdout.strip()
    if not out:
        log(f"agent: empty stdout (rc={res.returncode}) {res.stderr[-200:]}")
        return "Sorry, something went wrong."
    try:
        data = json.loads(out)
        reply = (data.get("result", {}).get("meta", {})
                 .get("finalAssistantVisibleText", ""))
    except json.JSONDecodeError:
        reply = out
    return reply.strip()


def speakable(text: str, limit: int = 420) -> str:
    """Strip markdown/URLs so TTS does not read punctuation soup."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"https?://\S+", "link", t)
    t = re.sub(r"^[#>*\-\s]+", "", t, flags=re.M)
    t = re.sub(r"[*_`]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        cut = t[:limit]
        t = cut[:cut.rfind(" ")][:limit] + "."
    return t


def _level(data: bytes) -> float:
    """Peak level of a raw s16 mono chunk, 0..1."""
    if not data:
        return 0.0
    samples = array.array("h")
    samples.frombytes(data[: len(data) - (len(data) % 2)])
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return 0.0
    peak = max(max(samples), -min(samples))
    return peak / 32768.0


def strip_wake(text: str) -> str:
    """Drop "hey/okay" plus the (fuzzy-mangled) wake name from a transcript."""
    out: list[str] = []
    dropped_prefix = False
    dropped_name = False
    for w in text.split():
        clean = re.sub(r"[^a-z']", "", w.lower())
        if not dropped_prefix and clean in WAKE_PREFIX:
            dropped_prefix = True
            continue
        if not dropped_name and looks_like_wake_name(clean):
            dropped_name = True
            continue
        out.append(w)
    return " ".join(out).strip(" ,.?!")


def _scan_levels(audio: bytes) -> tuple[float, float]:
    """(speech_seconds, trailing_silence_seconds) for a blob of mic audio."""
    speech = 0.0
    silence = 0.0
    frame = CHUNK
    step = frame / (RATE * 2)
    for i in range(0, len(audio), frame):
        if _level(audio[i:i + frame]) > SILENCE_RMS:
            speech += step
            silence = 0.0
        else:
            silence += step
    return speech, silence


class Capture(NamedTuple):
    """One command capture: the transcript plus the timings the log needs."""

    text: str
    speech: float      # seconds of audio above the level gate
    decode: float      # whisper seconds spent inside this capture
    waited: float      # wall seconds from `start` to giving up
    extended: bool     # the endpoint guard held the gate open for a re-decode


def followup_cue(mic: "MicBuffer", timing: dict[str, float] | None = None) -> int:
    """Play the ascending "still listening" cue; return the capture cursor.

    2026-12-03 (Jeremy): a reply that invites another turn used to drop straight
    into a silent 4s window, so there was no way to tell "still listening" from
    "done". The cue now lands the moment the reply audio ends.

    The returned cursor is taken AFTER the cue finishes, for two reasons: the
    ~1.3s tone must never be captured as the follow-up command, and (because the
    caller times the window from that cursor) the cue must not eat into
    `FOLLOWUP_WINDOW` -- the user gets the full 4s of listening after the cue.

    A cue failure must never cost the turn: the error is logged and the window
    opens anyway.
    """
    t_ch = time.perf_counter()
    try:
        rc = chime("up")
    except Exception as exc:
        rc = FUP_CHIME_RC_FAIL
        log(f"followup chime failed ({exc}), opening window anyway")
    cue_s = time.perf_counter() - t_ch
    cursor = mic.mark()
    log(f"followup chime played (up, rc={rc}, {int(cue_s * 1000)}ms)")
    if timing is not None:
        timing["fup_chime"] = cue_s
    return cursor


def open_followup_window(mic: "MicBuffer",
                         timing: dict[str, float] | None = None) -> Capture:
    """Cue, then listen: the follow-up turn's one entry point (2026-12-03).

    Split out so the ordering contract -- ascending chime strictly before
    `capture_command()` -- is testable without a mic (see tests).
    """
    return capture_command(mic, followup_cue(mic, timing), followup=True)


def capture_command(mic: "MicBuffer", start: int, preseed: bytes = b"",
                    followup: bool = False) -> Capture:
    """Collect audio from absolute offset `start` until speech ends; transcribe.

    `preseed` is speech already buffered before this call (e.g. spoken while
    whisper was transcribing the wake phrase) and is transcribed together with
    the live audio. Returns an empty Capture when nothing was said.

    Endpoint guard (Jeremy 2026-12-02): the gate closes after
    `CMD_END_SILENCE` of silence, but the transcript is decoded right there and
    checked with `needs_more_speech()`. A dangling ending ("...for", "...and")
    keeps the gate open to `CMD_END_SILENCE_MAX` and re-decodes exactly once,
    accepting whatever comes back. No chime is ever played from in here: the ack
    must not bleed into the far-field mic while audio is still being captured.
    """
    audio = bytearray(preseed)
    STATE.set_phase(PHASE_FOLLOWUP if followup else PHASE_CAPTURE)
    speech, silence = _scan_levels(preseed)
    peak = _level(preseed) if preseed else 0.0
    cursor = start
    started = time.time()
    deadline = started + CMD_MAX
    gate = CMD_END_SILENCE
    decode_total = 0.0
    extended = False
    decoded = False
    text = ""
    while True:
        pairs = mic.next_chunks(cursor)
        if not pairs:
            if not followup and speech == 0 \
                    and time.time() - started > CMD_EMPTY_MAX:
                # Give-up reason logged once (2026-12-03): nothing said at all
                # after a confirmed wake, so the user knows why the turn died.
                log(f"command: empty, nothing said within {CMD_EMPTY_MAX:.1f}s")
                break
            if followup and speech == 0 and time.time() - started > FOLLOWUP_WINDOW:
                break
            if time.time() > deadline:
                break
            mic.wait(cursor, 0.05)
            continue
        for off, data in pairs:
            cursor = off + len(data)
            audio += data
            lvl = _level(data)
            peak = max(peak, lvl)
            if lvl > SILENCE_RMS:
                speech += CHUNK / (RATE * 2)
                silence = 0.0
            else:
                silence += CHUNK / (RATE * 2)
        if time.time() > deadline:
            break
        if speech < CMD_MIN_SPEECH or silence < gate:
            continue
        # Gate reached: decode now and decide whether the sentence really ended.
        t_dec = time.perf_counter()
        text = whisper_text(bytes(audio)) if speech > 0 else ""
        decode_total += time.perf_counter() - t_dec
        decoded = True
        if not extended and silence < CMD_END_SILENCE_MAX \
                and needs_more_speech(text):
            extended = True
            gate = CMD_END_SILENCE_MAX
            continue
        break
    if speech > 0 and not decoded:
        t_dec = time.perf_counter()
        text = whisper_text(bytes(audio))
        decode_total += time.perf_counter() - t_dec
    waited = time.time() - started
    STATE.set_transcript(text)
    db = 20 * math.log10(peak) if peak > 0 else -90.0
    if followup:
        log(f"followup: peak={db:.1f} dBFS speech={speech:.1f}s "
            f"dec={decode_total:.2f}s ext={int(extended)} text={text!r}")
    else:
        log(f"command: speech={speech:.1f}s peak={db:.1f} dBFS "
            f"dec={decode_total:.2f}s ext={int(extended)} text={text!r}")
    return Capture(text, speech, decode_total, waited, extended)


def _whisper(name: str = CMD_MODEL_NAME):
    """Cached local faster-whisper model, int8 CPU.

    Wake checks use the small `tiny.en` (about 0.3s vs 0.6s measured on Jeremy's
    own samples, 2026-12-02); command transcripts keep `base.en` for accuracy.
    """
    if name not in _WHISPER:
        from faster_whisper import WhisperModel
        _WHISPER[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _WHISPER[name]


_WHISPER: dict[str, object] = {}


def whisper_text(raw: bytes, fast: bool = False) -> str:
    """Transcribe a clip with the local whisper model.

    fast=True uses greedy decoding with no VAD pass: used for the wake check so
    the chime fires close behind the wake phrase instead of ~2s later.
    """
    import numpy as np
    if len(raw) < int(RATE * 2 * 0.3):
        return ""
    audio = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype=np.int16)
    audio = audio.astype(np.float32) / 32768.0
    if fast:
        model, kwargs = _whisper(WAKE_MODEL_NAME), dict(beam_size=1, vad_filter=False)
    else:
        model, kwargs = _whisper(CMD_MODEL_NAME), dict(beam_size=5, vad_filter=True)
    segs, _ = model.transcribe(audio, language="en", **kwargs)
    return " ".join(s.text for s in segs).strip()


def save_sample(raw: bytes, tag: str) -> None:
    """Keep rejected/accepted wake audio so we can audit the detector later."""
    try:
        d = os.path.join(STATE_DIR, f"{tag}s")
        os.makedirs(d, exist_ok=True)
        files = sorted(os.listdir(d))
        for old in files[:-20]:          # keep the newest 20 only
            os.unlink(os.path.join(d, old))
        path = os.path.join(d, f"{time.strftime('%Y%m%d-%H%M%S')}.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(raw)
    except Exception as exc:
        log(f"save_sample failed: {exc}")


# --- heard-but-not-woken notifier (Jeremy 2026-12-03, review P0-1) ------------
# The top failure mode was silence: room speech is transcribed, fails the wake
# check, and is discarded with zero feedback (2026-12-02: a reminder Jeremy was
# sure he had created was never made, and it took a day to notice). When a
# long, clearly-directed segment misses the wake word, push one Telegram line so
# the miss is visible within seconds.
NOTIFY_CHAT_ID = "726163413"
NOTIFY_SCRIPT = os.path.join(WS, "scripts", "telegram_send.py")
NOTIFY_MIN_SPEECH = 2.5      # shorter blips are not worth a message
NOTIFY_RATE = 30.0           # at most one notification per 30s
NOTIFY_DUP_WINDOW = 600.0    # identical text inside 10 min is dropped
# Action phrases that mean "Jeremy was telling Pudgy to do something".
UNWOKEN_PHRASES = ("remind me", "set a", "create", "schedule", "what time",
                   "add a", "cancel")
UNWOKEN_BODY = ('Pudgy heard this but no wake word was detected, so nothing '
                'was saved:\n\n"{}"\n\nSay "hey pudgy" first.')

_notify_last = 0.0
_notify_seen: dict[str, float] = {}
_notify_runner = None    # tests inject a fake; None -> subprocess.run below


def notify_reset() -> None:
    """Reset notifier state (tests; also handy after a manual restart)."""
    global _notify_last
    _notify_last = 0.0
    _notify_seen.clear()


def _notify_send(text: str) -> int:
    """Deliver one notification; never raises, returns the exit code."""
    runner = _notify_runner
    msg = UNWOKEN_BODY.format(text)
    try:
        if runner is not None:
            return int(runner(msg) or 0)
        proc = subprocess.run([sys.executable, NOTIFY_SCRIPT,
                               NOTIFY_CHAT_ID, msg],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, timeout=15)
        return proc.returncode
    except Exception as exc:      # a notifier must never kill the voice loop
        log(f"notify: failed: {exc}")
        return -1


def notify_unwoken(text: str, speech_seconds: float) -> bool:
    """Send "heard but not woken" once; True when a message was attempted.

    Fires only for real speech (>= NOTIFY_MIN_SPEECH seconds) that either
    carries the fuzzy wake name or an action phrase, so ordinary room chatter
    and short blips never message Jeremy. An exact repeat of the same text
    within NOTIFY_DUP_WINDOW is dropped (a person repeating a sentence after
    the device ignored it must not double-message), as is anything inside the
    NOTIFY_RATE window.
    """
    global _notify_last
    text = (text or "").strip()
    if not text or speech_seconds < NOTIFY_MIN_SPEECH:
        return False
    words = re.findall(r"[a-z']+", text.lower())
    directed = any(looks_like_wake_name(w) for w in words) \
        or any(p in text.lower() for p in UNWOKEN_PHRASES)
    if not directed:
        return False
    now = time.time()
    if now - _notify_last < NOTIFY_RATE:
        log(f"notify: suppressed (rate limit) {text!r}")
        return False
    key = " ".join(text.lower().split())
    last = _notify_seen.get(key)
    if last is not None and now - last < NOTIFY_DUP_WINDOW:
        log(f"notify: suppressed (duplicate) {text!r}")
        return False
    _notify_last = now
    _notify_seen[key] = now
    for old in [k for k, t in _notify_seen.items() if now - t > NOTIFY_DUP_WINDOW]:
        _notify_seen.pop(old, None)
    rc = _notify_send(text)
    log(f"notify: sent rc={rc} speech={speech_seconds:.1f}s text={text!r}")
    return True


def run(seconds: float | None = None, once: bool = False,
        stop_event: threading.Event | None = None) -> int:
    """Wake-word loop: buffered mic -> whisper -> chime -> command -> reply.

    Vosk's grammar spotter was dropped: it either forced random speech onto the
    wake phrases (false chimes) or missed real wake words on this far-field mic.
    A speech segment is cut by level, transcribed by local whisper, and the wake
    phrase is matched fuzzily against that transcript.

    Ordering (Jeremy 2026-12-02): mic is drained by a background thread at all
    times, so the chime can play the instant a wake is confirmed without losing
    the words spoken while whisper was still decoding, and each segment is cut
    from absolute offsets so segments can no longer overlap or double-report.

    `stop_event` (2026-12-03) lets the dev dashboard stop the loop from another
    thread. Default None keeps the server path (Ctrl-C / systemd) identical.
    """
    STATE.set_backend(BACKEND.describe())
    STATE.set_phase(PHASE_IDLE)
    for direction in ("up", "down", "ack"):
        ensure_chime(direction)   # render all three up front, not on first use
    # Warm BOTH models: the wake path uses tiny.en and commands use base.en, so
    # warming only the default left the first wake after every restart paying a
    # cold base.en load (~0.5s) for no reason (Jeremy 2026-12-02).
    t_warm = time.perf_counter()
    for name in (WAKE_MODEL_NAME, CMD_MODEL_NAME):
        _whisper(name)
    log(f"whisper: warmed {WAKE_MODEL_NAME} + {CMD_MODEL_NAME} "
        f"in {time.perf_counter() - t_warm:.2f}s")
    proc = open_mic()
    mic = MicBuffer(proc).start()
    log(f"run: started (agent={AGENT_KEY})")
    last_wake = 0.0
    idle_peak = 0.0
    t0 = time.time()
    cursor = mic.mark()
    preroll: list[tuple[int, bytes]] = []
    preroll_max = int(RATE * 2 * PREROLL_SECONDS)
    seg_start: int | None = None
    seg_bytes = 0
    silence = 0.0
    seg_voice_at = 0.0      # wall clock of the last above-gate chunk in a segment
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                log("run: stop requested")
                break
            if seconds and time.time() - t0 > seconds:
                break
            pairs = mic.next_chunks(cursor)
            if not pairs:
                if mic.dead:
                    log("run: mic lost, exiting so the unit restarts")
                    STATE.set_error("mic lost")
                    return 1
                mic.wait(cursor, 0.05)
                continue
            for off, data in pairs:
                cursor = off + len(data)
                lvl = _level(data)
                idle_peak = max(idle_peak, lvl)
                if seg_start is None:
                    preroll.append((off, data))
                    preroll_bytes = sum(len(d) for _, d in preroll)
                    while preroll and preroll_bytes > preroll_max:
                        preroll_bytes -= len(preroll[0][1])
                        preroll.pop(0)
                    if lvl > SILENCE_RMS:
                        seg_start = preroll[0][0]
                        seg_bytes = cursor - seg_start
                        preroll = []
                        silence = 0.0
                        seg_voice_at = time.time()
                    continue
                seg_bytes = cursor - seg_start
                if lvl > SILENCE_RMS:
                    silence = 0.0
                    seg_voice_at = time.time()
                else:
                    silence += CHUNK / (RATE * 2)
                too_long = seg_bytes >= int(RATE * 2 * 8)
                if silence < SEG_END_SILENCE and not too_long:
                    continue
                seg_end = cursor
                segment = mic.blob(seg_start, seg_end)
                seg_speech, _ = _scan_levels(segment)   # for the notifier
                seg_start = None
                preroll = []
                close_s = time.time() - seg_voice_at if seg_voice_at else 0.0
                t_dec = time.perf_counter()
                text = whisper_text(segment, fast=True)
                wake_dec = time.perf_counter() - t_dec
                if not text:
                    continue
                if time.time() - last_wake < WAKE_COOLDOWN:
                    continue
                if not is_wake(text, allow_bare=True):
                    log(f"heard (no wake): {text!r}")
                    notify_unwoken(text, seg_speech)
                    continue
                try:
                    save_sample(segment, "accept")
                    last_wake = time.time()
                    STATE.count_wake()
                    STATE.set_transcript(text)
                    STATE.set_phase(PHASE_WAKE)
                    log(f"WAKE: {text!r}")
                    # Chime first, right after the wake is confirmed. Whatever was
                    # said while whisper decoded is still buffered and becomes the
                    # command; audio recorded during the chime itself is skipped.
                    chime_from = mic.mark()
                    t_ch = time.perf_counter()
                    rc = chime("up")
                    chime_s = time.perf_counter() - t_ch
                    chime_to = mic.mark()
                    log(f"chime played (up, rc={rc}, {int(chime_s * 1000)}ms)")
                    command = strip_wake(text)
                    if len(command.split()) >= 2:
                        log(f"command (same breath): {command!r}")
                        cap = Capture(command, 0.0, 0.0, 0.0, False)
                    else:
                        pre = mic.blob(seg_end, chime_from)
                        cap = capture_command(mic, chime_to, preseed=pre)
                        command = cap.text
                    cursor = mic.mark()
                    if not command:
                        # Wake word followed by nothing: the user cancelled, so the
                        # descending tone closes the turn (Jeremy 2026-12-02).
                        log("command: empty, request cancelled")
                        # Still log gap 1 (close + wake decode + chime), otherwise a
                        # cancelled wake is the one turn type with no timing data.
                        log(fmt_timing({"close": close_s, "wake": wake_dec,
                                        "chime": chime_s, "cmd": cap.waited,
                                        "cmd_dec": cap.decode}, " (cancelled)"))
                        STATE.set_phase(PHASE_CANCELLED)
                        log(f"cancel chime played (down, rc={chime('down')})")
                        STATE.set_phase(PHASE_IDLE)
                        continue
                    turn = command
                    round_no = 0
                    timing = {"close": close_s, "wake": wake_dec,
                              "chime": chime_s, "cmd": cap.waited,
                              "cmd_dec": cap.decode}
                    while turn:
                        round_no += 1
                        tag = "" if round_no == 1 else f" [{round_no}]"
                        # Ack chime and agent call overlap (see ask_with_ack);
                        # the ack has finished before speak() is reached.
                        reply = ask_with_ack(turn, timing)
                        log(f"reply{tag}: {reply[:160]!r}")
                        STATE.set_reply(reply, timing)
                        if reply:
                            speak(speakable(reply), timing)
                        log(fmt_timing(timing, tag))
                        STATE.set_timings(timing)
                        listen = needs_followup(reply)
                        log(f"followup needed{tag}: {listen}")
                        if not listen:
                            break
                        # Ascending cue now opens the window (Jeremy 2026-12-03):
                        # it plays as the reply ends, and the window is timed
                        # from AFTER the cue so the ~1.3s tone neither becomes
                        # the captured command nor eats the 4s listening time.
                        # Only a silent close still gets the descending tone.
                        cap = open_followup_window(mic, timing)
                        cursor = mic.mark()
                        turn = cap.text
                        # Keep the cue seconds on the line for the round it opened
                        # (2026-12-03): fmt_timing ran before the cue was played,
                        # so this is the only turn whose line can show it.
                        cue = timing.get("fup_chime")
                        timing = {"cmd": cap.waited, "cmd_dec": cap.decode}
                        if cue is not None:
                            timing["fup_chime"] = cue
                        if not turn:
                            log(f"followup{tag}: nothing within {FOLLOWUP_WINDOW:.0f}s")
                            STATE.set_phase(PHASE_CANCELLED)
                            chime("down")
                            break
                        log(f"followup{tag}: {turn!r}")
                    cursor = mic.mark()
                    seg_start = None
                    preroll = []
                    STATE.set_phase(PHASE_IDLE)
                except Exception:
                    log(f"turn failed: {traceback.format_exc(limit=3)}")
                    STATE.set_error("turn failed")
                    STATE.set_phase(PHASE_IDLE)
                    cursor = mic.mark()
                    seg_start = None
                    preroll = []
                    continue
            if once:
                break
    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
        proc.terminate()
        STATE.set_phase(PHASE_STOPPING)
        log(f"run: stopped (idle peak {20 * math.log10(idle_peak) if idle_peak else -90:.1f} dBFS)")
    return 0


def record(seconds: float = 4.0) -> int:
    """Mic sanity check: capture a few seconds and show level + transcript."""
    os.makedirs(STATE_DIR, exist_ok=True)
    wav = os.path.join(STATE_DIR, "cmd.wav")
    want = int(RATE * 2 * seconds)
    proc = open_mic()
    buf = bytearray()
    try:
        while len(buf) < want:
            data = proc.stdout.read(min(CHUNK, want - len(buf)))
            if not data:
                break
            buf += data
    finally:
        proc.terminate()
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(buf))
    frames = bytes(buf)
    text = whisper_text(frames)
    db = 20 * math.log10(_level(frames) or 1e-9)
    log(f"record: peak {db:.1f} dBFS | text={text!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """CLI parser. No subcommand at all means "dev dashboard" (2026-12-03).

    The backend/agent flags are on a parent parser so they work both bare
    (`pudgy_voice.py --mock-agent`) and after the subcommand
    (`pudgy_voice.py run --mock-agent`).
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backend", choices=("linux", "darwin"), default=None,
                        help="audio backend (default: this platform)")
    common.add_argument("--device", default=None,
                        help='input device: macOS avfoundation spec (:default) or "list"')
    common.add_argument("--agent-cmd", default=None,
                        help="agent command template with {session} and {message}")
    common.add_argument("--mock-agent", action="store_true",
                        help="canned agent replies, no OpenClaw gateway needed")
    common.add_argument("--headless", action="store_true",
                        help="plain loop, no terminal dashboard (server mode)")
    ap = argparse.ArgumentParser(description="Pudgy local voice loop (M1A)",
                                 parents=[common])
    sub = ap.add_subparsers(dest="cmd", required=False)
    p_run = sub.add_parser("run", parents=[common],
                           help="plain loop (alias for --headless)")
    p_run.add_argument("--seconds", type=float, default=None)
    p_run.add_argument("--once", action="store_true")
    p_rec = sub.add_parser("record", parents=[common])
    p_rec.add_argument("--seconds", type=float, default=4.0)
    p_say = sub.add_parser("say", parents=[common])
    p_say.add_argument("text")
    sub.add_parser("chime", parents=[common])
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        backend = set_backend(pv_backends.get_backend(args.backend, args.device))
    except BackendError as exc:
        print(f"backend: {exc}", file=sys.stderr)
        return 2
    if args.device == "list":
        print(f"backend={backend.name} ({backend.describe()})")
        for line in backend.list_devices():
            print(line)
        return 0
    configure_agent(args.agent_cmd, args.mock_agent)
    try:
        backend.check()
    except BackendError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if args.cmd == "record":
        return record(args.seconds)
    if args.cmd == "say":
        speak(args.text)
        return 0
    if args.cmd == "chime":
        return _play_chimes()
    if args.cmd == "run" or args.headless:
        return run(getattr(args, "seconds", None), getattr(args, "once", False))
    return _run_dev_ui()


def _run_dev_ui() -> int:
    """Bare invocation: loop + terminal dashboard (2026-12-03).

    Imported lazily so `--headless` / `run` never import curses or pv_ui: the
    server path must stay exactly as it was.
    """
    sys.modules.setdefault("pudgy_voice", sys.modules[__name__])
    import pv_ui
    return pv_ui.main_ui()
def _play_chimes() -> int:
    """The `chime` subcommand: regenerate and play both tones."""
    rc = 0
    for direction in ("down", "up"):
        p = CHIME_DOWN if direction == "down" else CHIME_UP
        if os.path.exists(p):
            os.unlink(p)
        rc |= chime(direction)
        time.sleep(0.4)
    return rc


if __name__ == "__main__":
    sys.exit(main())
