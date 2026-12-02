"""Hermetic tests for the 2026-12-02 latency changes.

  * needs_more_speech()  -- the endpoint-completeness heuristic (gap 2)
  * fmt_timing()         -- the per-turn timing log line
  * ask_with_ack()       -- ack chime overlaps the agent call, and the ack is
                            always finished before the caller can speak
  * capture_command()    -- gate at CMD_END_SILENCE, hold-open + one re-decode
                            when the transcript dangles, and NO chime while the
                            mic is still being captured

Run: python3 -m unittest tests.test_voice_units -v   (collected via the runner)
"""
from __future__ import annotations

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pudgy_voice as pv  # noqa: E402

# Same guard as the main test module: standalone runs of this file must not
# write fake `command:`/`mic:` lines into the live listen.log.
if getattr(pv, "LOG", "").endswith("listen.log"):
    import tempfile
    pv.LOG = tempfile.NamedTemporaryFile(delete=False, suffix=".log").name


def tone_bytes(seconds: float, freq: int = 440) -> bytes:
    """Synthetic s16 mono tone (same idea as the main test module's helper)."""
    import array
    import math
    buf = array.array("h")
    for i in range(int(pv.RATE * seconds)):
        buf.append(int(12000 * math.sin(2 * math.pi * freq * i / pv.RATE)))
    if sys.byteorder == "big":
        buf.byteswap()
    return buf.tobytes()


class NeedsMoreSpeechTest(unittest.TestCase):
    """A command must not be cut off while the sentence is still dangling."""

    def test_dangling_connectors_are_incomplete(self):
        for text in ("set a timer for", "remind me to", "what's the weather in",
                     "call my", "turn the lights on and", "add milk to the",
                     "I want to know about"):
            self.assertTrue(pv.needs_more_speech(text), text)

    def test_complete_sounding_commands_are_fine(self):
        for text in ("set a timer for noon", "what's the weather like",
                     "turn it up", "call my wife", "play some music",
                     "remind me to buy milk"):
            self.assertFalse(pv.needs_more_speech(text), text)

    def test_trailing_punctuation_signals_a_pause(self):
        self.assertTrue(pv.needs_more_speech("so I was thinking,"))
        self.assertTrue(pv.needs_more_speech("call him at the-"))
        self.assertFalse(pv.needs_more_speech("Set a timer for noon."))

    def test_empty_text_is_not_incomplete(self):
        """Nothing heard = nothing to salvage; do not hold the mic open."""
        for text in ("", None, "   ", "..."):
            self.assertFalse(pv.needs_more_speech(text), repr(text))

    def test_case_and_punctuation_do_not_matter(self):
        self.assertTrue(pv.needs_more_speech("Remind me TO"))
        self.assertTrue(pv.needs_more_speech("what about the lights and!"))


class FmtTimingTest(unittest.TestCase):
    def test_known_keys_keep_their_order(self):
        # deliberately out of order on the way in
        got = pv.fmt_timing({"play": 3.1, "close": 0.35, "wake": 0.31,
                             "chime": 1.3})
        self.assertEqual(got, "timing: close=0.35 wake=0.31 chime=1.30 play=3.10")

    def test_unknown_keys_come_last_alphabetically(self):
        got = pv.fmt_timing({"zeta": 1, "close": 0.5, "alpha": 2})
        self.assertEqual(got, "timing: close=0.50 alpha=2.00 zeta=1.00")

    def test_tag_and_partial_dicts(self):
        self.assertEqual(pv.fmt_timing({"cmd": 2.0}, " [2]"), "timing [2]: cmd=2.00")
        self.assertEqual(pv.fmt_timing({}), "timing:")


class AskWithAckTest(unittest.TestCase):
    """The ack must overlap the agent call but finish before speak()."""

    def setUp(self):
        self._ask, self._chime = pv.ask_agent, pv.chime
        self.events: list[tuple[str, float]] = []
        self.t0 = time.perf_counter()

    def tearDown(self):
        pv.ask_agent, pv.chime = self._ask, self._chime

    def _stamp(self, name: str) -> None:
        self.events.append((name, time.perf_counter() - self.t0))

    def test_agent_and_chime_run_concurrently(self):
        def ask(_text):
            self._stamp("agent_start")
            time.sleep(0.30)
            self._stamp("agent_end")
            return "ok"

        def ack(_direction):
            self._stamp("ack_start")
            time.sleep(0.30)
            self._stamp("ack_end")
            return 0

        pv.ask_agent, pv.chime = ask, ack
        timing: dict[str, float] = {}
        started = time.perf_counter()
        reply = pv.ask_with_ack("hello", timing)
        elapsed = time.perf_counter() - started

        self.assertEqual(reply, "ok")
        names = [n for n, _ in self.events]
        # the ack started before the agent finished, i.e. they overlapped
        self.assertLess(names.index("ack_start"), names.index("agent_end"))
        self.assertLess(names.index("agent_start"), names.index("ack_end"))
        # and the call took the max, not the sum
        self.assertGreaterEqual(elapsed, 0.29)
        self.assertLess(elapsed, 0.55)
        self.assertAlmostEqual(timing["overlap"], 0.30, delta=0.12)
        self.assertIn("ack", timing)
        self.assertIn("agent", timing)

    def test_fast_reply_still_waits_for_the_ack(self):
        """A reply that beats the chime must not be spoken over the chime."""

        def ask(_text):
            return "instant"

        def ack(_direction):
            self._stamp("ack_start")
            time.sleep(0.25)
            self._stamp("ack_end")
            return 0

        pv.ask_agent, pv.chime = ask, ack
        pv.ask_with_ack("hello")
        self.assertEqual([n for n, _ in self.events], ["ack_start", "ack_end"])
        self.assertGreaterEqual(self.events[-1][1], 0.24)

    def test_agent_error_is_raised_after_the_ack(self):
        def ask(_text):
            raise RuntimeError("boom")

        def ack(_direction):
            self._stamp("ack_end")
            return 0

        pv.ask_agent, pv.chime = ask, ack
        with self.assertRaises(RuntimeError):
            pv.ask_with_ack("hello")
        self.assertEqual([n for n, _ in self.events], ["ack_end"])

    def test_empty_reply_becomes_empty_string(self):
        pv.ask_agent = lambda _text: None
        pv.chime = lambda _direction: 0
        self.assertEqual(pv.ask_with_ack("hello"), "")


class FakeMic:
    """Scripted chunks, then endless silence -- like a live arecord pipe."""

    def __init__(self, chunks: list[bytes]):
        self.chunks = list(chunks)
        self.pos = 0
        self.silence = b"\x00" * pv.CHUNK
        self.cursor = 0
        self.started = time.time()

    def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
        data = self.chunks[self.pos] if self.pos < len(self.chunks) else self.silence
        self.pos += 1
        if time.time() - self.started > 10:   # never spin forever on a bug
            raise AssertionError("FakeMic: capture_command never returned")
        pair = (self.cursor, data)
        self.cursor += len(data)
        return [pair]

    def wait(self, cursor: int, timeout: float = 0.25) -> None:
        time.sleep(0)


class CaptureEndpointTest(unittest.TestCase):
    """Gate/guard behaviour of capture_command, with whisper and chimes faked."""

    def setUp(self):
        self._whisper, self._chime = pv.whisper_text, pv.chime
        self._end, self._max = pv.CMD_END_SILENCE, pv.CMD_END_SILENCE_MAX
        self._cmd_max = pv.CMD_MAX
        pv.CMD_END_SILENCE, pv.CMD_END_SILENCE_MAX = 0.05, 0.25
        pv.CMD_MAX = 0.5            # an endless fake feed must still terminate
        self.chimes: list[str] = []
        pv.chime = lambda direction: self.chimes.append(direction) or 0
        self.decodes: list[str] = []

    def tearDown(self):
        pv.whisper_text, pv.chime = self._whisper, self._chime
        pv.CMD_END_SILENCE, pv.CMD_END_SILENCE_MAX = self._end, self._max
        pv.CMD_MAX = self._cmd_max

    def _mic(self, speech_chunks: int = 4) -> FakeMic:
        tone = tone_bytes(pv.CHUNK / (pv.RATE * 2), 440)[:pv.CHUNK]
        self.assertEqual(len(tone), pv.CHUNK)
        return FakeMic([tone] * speech_chunks)

    def _script(self, *texts):
        """whisper stub returning each text in turn (last one repeats)."""
        seq = list(texts)

        def fake(raw, fast=False):
            idx = min(len(self.decodes), len(seq) - 1)
            self.decodes.append(seq[idx])
            return seq[idx]

        pv.whisper_text = fake

    def test_complete_transcript_decodes_once(self):
        self._script("set a timer for noon")
        cap = pv.capture_command(self._mic(), 0)
        self.assertEqual(cap.text, "set a timer for noon")
        self.assertFalse(cap.extended)
        self.assertEqual(len(self.decodes), 1)

    def test_dangling_transcript_holds_the_gate_open_once(self):
        self._script("set a timer for", "set a timer for noon")
        cap = pv.capture_command(self._mic(), 0)
        self.assertEqual(cap.text, "set a timer for noon")
        self.assertTrue(cap.extended)
        self.assertEqual(len(self.decodes), 2)
        # the extra wait is bounded by the hard cap, not by CMD_MAX
        self.assertLess(cap.waited, 2.0)

    def test_still_incomplete_at_the_hard_cap_is_accepted(self):
        self._script("remind me to", "remind me to")
        cap = pv.capture_command(self._mic(), 0)
        self.assertEqual(cap.text, "remind me to")
        self.assertTrue(cap.extended)
        self.assertEqual(len(self.decodes), 2)

    def test_no_chime_while_the_mic_is_being_captured(self):
        self._script("call my", "call my wife please")
        pv.capture_command(self._mic(), 0)
        self.assertEqual(self.chimes, [])

    def test_silence_only_capture_returns_empty(self):
        mic = FakeMic([])                       # never any speech
        pv.whisper_text = lambda raw, fast=False: self.decodes.append("") or ""
        cap = pv.capture_command(mic, 0, followup=True)
        self.assertEqual(cap.text, "")
        self.assertLess(cap.waited, 2.0)
        self.assertEqual(self.decodes, [])      # no speech => no decode
