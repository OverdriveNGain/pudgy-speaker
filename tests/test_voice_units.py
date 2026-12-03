"""Hermetic unit tests: no mic, no audio device, no network.

Covers the two pieces of logic that are easy to break and hard to notice:
  * needs_followup() -- the reply-text heuristic that opens the 4s window
  * MicBuffer        -- offset/blob/next_chunks bookkeeping of the mic thread

Run: python3 -m unittest tests.test_voice_units -v
"""
from __future__ import annotations

import array
import os
import sys
import time
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pudgy_voice as pv  # noqa: E402

# Tests must not write into the live listen.log (they did once, and the
# "mic: arecord exited" lines from test fakes looked like a real mic failure).
_TEST_LOG = tempfile.NamedTemporaryFile(delete=False, suffix=".log").name
pv.LOG = _TEST_LOG


class FakeStdout:
    """Stands in for arecord's pipe: serves fixed-size CHUNK slices, then b""."""

    def __init__(self, data: bytes, chunk: int = pv.CHUNK):
        self.data = data
        self.chunk = chunk
        self.pos = 0
        self.reads = 0

    def read(self, n: int) -> bytes:
        self.reads += 1
        if self.pos >= len(self.data):
            time.sleep(0.01)
            return b""
        size = min(self.chunk, n)
        out = self.data[self.pos:self.pos + size]
        self.pos += len(out)
        return out


class FakeProc:
    """Stand-in for the arecord Popen: EOF once data runs out, then 'exits'."""

    def __init__(self, stdout):
        self.stdout = stdout
        self.returncode = None

    def poll(self):
        if getattr(self.stdout, "pos", 0) >= len(getattr(self.stdout, "data", b"")):
            self.returncode = 0
        return self.returncode

    def terminate(self):
        self.returncode = -15


def tone_bytes(seconds: float = 0.5, freq: int = 440) -> bytes:
    """Synthetic s16 mono tone; length is not a multiple of CHUNK on purpose."""
    import math
    n = int(pv.RATE * seconds)
    buf = array.array("h")
    for i in range(n):
        buf.append(int(12000 * math.sin(2 * math.pi * freq * i / pv.RATE)))
    if sys.byteorder == "big":
        buf.byteswap()
    return buf.tobytes()


class NeedsFollowupTest(unittest.TestCase):
    def test_empty_is_false(self):
        self.assertFalse(pv.needs_followup(""))
        self.assertFalse(pv.needs_followup(None))
        self.assertFalse(pv.needs_followup("   "))

    def test_closing_statement_is_false(self):
        self.assertFalse(pv.needs_followup("Reminder set for noon."))
        self.assertFalse(pv.needs_followup("Done, it's on your list."))
        self.assertFalse(pv.needs_followup("The weather is sunny and warm today."))

    def test_question_mark_is_true(self):
        self.assertTrue(pv.needs_followup("Should I set it for noon?"))
        self.assertTrue(pv.needs_followup("What did you mean?"))

    def test_followup_phrase_without_question_mark(self):
        for text in ("Would you like me to add that",
                     "Do you want the reminder at noon",
                     "Let me know if you want it changed",
                     "Go ahead and tell me the time"):
            self.assertTrue(pv.needs_followup(text), text)

    def test_question_mark_only_counts_near_the_end(self):
        long_prefix = "x" * 200 + "? " + "y" * 200
        self.assertFalse(pv.needs_followup(long_prefix))

    def test_none_of_the_phrases_is_a_false_positive(self):
        for text in ("I saved your note.", "Calling your wife now.",
                     "That is all."):
            self.assertFalse(pv.needs_followup(text), text)


class MicBufferTest(unittest.TestCase):
    """MicBuffer must behave like an addressable tape, not a stream."""

    def setUp(self):
        self.payload = tone_bytes(1.0)
        self.assertEqual(len(self.payload) % 2, 0, "s16 payload must be even")
        self.stdout = FakeStdout(self.payload)
        self.mic = pv.MicBuffer(FakeProc(self.stdout)).start()

    def tearDown(self):
        self.mic.stop()

    def _wait_end(self, timeout: float = 3.0) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            end = self.mic.mark()
            if end >= len(self.payload):
                return end
            time.sleep(0.01)
        self.fail(f"buffer stalled at {self.mic.mark()}/{len(self.payload)}")

    def test_mark_reaches_full_payload(self):
        self.assertEqual(self._wait_end(), len(self.payload))

    def test_mark_is_monotonic(self):
        first = self.mic.mark()
        self._wait_end()
        self.assertGreaterEqual(self.mic.mark(), first)

    def test_next_chunks_from_zero_returns_whole_payload(self):
        self._wait_end()
        pairs = self.mic.next_chunks(0)
        self.assertTrue(pairs)
        self.assertEqual(pairs[0][0], 0)
        self.assertEqual(b"".join(d for _, d in pairs), self.payload)
        # offsets are contiguous
        for (off, data), (next_off, _) in zip(pairs, pairs[1:]):
            self.assertEqual(off + len(data), next_off)

    def test_next_chunks_trims_first_chunk_to_cursor(self):
        self._wait_end()
        cursor = pv.CHUNK + 100
        pairs = self.mic.next_chunks(cursor)
        self.assertTrue(pairs)
        self.assertEqual(pairs[0][0], cursor)
        # the first pair is trimmed to end where the second buffered chunk starts
        first_end = pv.CHUNK * 2
        self.assertEqual(pairs[0][1], self.payload[cursor:first_end])
        self.assertEqual(b"".join(d for _, d in pairs), self.payload[cursor:])

    def test_next_chunks_at_tail_is_empty(self):
        self._wait_end()
        cursor = self.mic.mark() + 2 * pv.CHUNK   # newer than everything buffered
        self.assertEqual(self.mic.next_chunks(cursor), [])

    def test_blob_spans_chunk_boundaries(self):
        self._wait_end()
        start, end = 1500, 1500 + 2 * pv.CHUNK + 777
        self.assertEqual(self.mic.blob(start, end), self.payload[start:end])

    def test_blob_open_ended_runs_to_newest(self):
        self._wait_end()
        start = pv.CHUNK * 2 + 3
        self.assertEqual(self.mic.blob(start), self.payload[start:])

    def test_blob_clips_to_held_audio(self):
        self._wait_end()
        self.assertEqual(self.mic.blob(0, 10), self.payload[:10])
        # asking past the newest byte returns nothing new
        self.assertEqual(self.mic.blob(self.mic.mark() + 100), b"")
        # a range entirely before the buffer start (start < 0 offset guard)
        self.assertEqual(self.mic.blob(0, 0), b"")

    def test_level_sees_the_tone(self):
        """Sanity: the synthetic tone is above the SILENCE_RMS gate."""
        self._wait_end()
        self.assertGreater(pv._level(self.payload[:pv.CHUNK]), pv.SILENCE_RMS)

    def test_short_reads_are_coalesced_to_chunk_size(self):
        payload = tone_bytes(0.5)
        self.assertEqual(len(payload), 4 * pv.CHUNK)
        stdout = FakeStdout(payload, chunk=340)
        mic = pv.MicBuffer(FakeProc(stdout)).start()
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline and mic.mark() < len(payload):
                time.sleep(0.01)
            self.assertEqual(mic.mark(), len(payload))
            chunks = list(mic.chunks)
            self.assertEqual(len(chunks), 4)
            self.assertTrue(all(len(d) == pv.CHUNK for _, d in chunks))
            self.assertEqual(mic.blob(0), payload)
        finally:
            mic.stop()


class MicBufferTrimTest(unittest.TestCase):
    """A tiny keep window must drop old chunks (rolling buffer behaviour)."""

    def test_old_chunks_are_evicted(self):
        payload = tone_bytes(0.6)
        stdout = FakeStdout(payload)
        mic = pv.MicBuffer(FakeProc(stdout), keep_seconds=0.001).start()
        try:
            deadline = time.time() + 3.0
            while time.time() < deadline and mic.mark() < len(payload):
                time.sleep(0.01)
            self.assertEqual(mic.mark(), len(payload))
            held = b"".join(d for _, d in list(mic.chunks))
            self.assertLess(len(held), len(payload))
            self.assertLessEqual(len(held), pv.CHUNK)   # only the newest chunk
            self.assertTrue(payload.endswith(held))
        finally:
            mic.stop()


class StripWakeTest(unittest.TestCase):
    """strip_wake() drops the prefix + fuzzy name, keeps the actual command."""

    def test_drops_prefix_and_name(self):
        self.assertEqual(pv.strip_wake("hey pudgy set a timer"), "set a timer")
        self.assertEqual(pv.strip_wake("Okay fudgy, turn it up"), "turn it up")

    def test_keeps_command_without_wake(self):
        self.assertEqual(pv.strip_wake("set a timer"), "set a timer")


if __name__ == "__main__":
    unittest.main()


class TestSplitSentences(unittest.TestCase):
    def test_splits_on_punctuation(self):
        import pudgy_voice as pv
        got = pv.split_sentences("Okay, no problem. Any more? Yes!")
        self.assertEqual(got, ["Okay, no problem.", "Any more?", "Yes!"])

    def test_single_sentence_and_empty(self):
        import pudgy_voice as pv
        self.assertEqual(pv.split_sentences("Just one line"), ["Just one line"])
        self.assertEqual(pv.split_sentences("   "), [])


class TestWakeMatching(unittest.TestCase):
    def setUp(self):
        import pudgy_voice as pv
        self.pv = pv

    def test_known_variants(self):
        for w in ("pudgy", "budgie", "paji", "pajima", "pudguru", "fudgy"):
            self.assertTrue(self.pv.looks_like_wake_name(w), w)

    def test_needs_prefix(self):
        self.assertTrue(self.pv.is_wake("Hey Pudgy"))
        self.assertTrue(self.pv.is_wake("Okay budgie"))
        self.assertFalse(self.pv.is_wake("Pudgy"))

    def test_background_speech_rejected(self):
        for t in ("Thank you very much.", "Hey fudgy", "Keep edgy", ""):
            if t == "Hey fudgy":
                continue  # accepted on purpose: a real wake said oddly
            self.assertFalse(self.pv.is_wake(t), t)

    def test_strip_wake_removes_prefix_and_name(self):
        self.assertEqual(self.pv.strip_wake("Okay Pudgy, what time is it"),
                         "what time is it")
        self.assertEqual(self.pv.strip_wake("Hey budgie are you there"),
                         "are you there")


class TestNeedsFollowup(unittest.TestCase):
    def setUp(self):
        import pudgy_voice as pv
        self.pv = pv

    def test_questions_open_window(self):
        self.assertTrue(self.pv.needs_followup("What time should I set it for?"))
        self.assertTrue(self.pv.needs_followup("Done. Let me know if you need more."))

    def test_closing_statements_do_not(self):
        self.assertFalse(self.pv.needs_followup("Reminder saved for noon."))
        self.assertFalse(self.pv.needs_followup("Okay."))
        self.assertFalse(self.pv.needs_followup(""))


class TestWakeNameOnly(unittest.TestCase):
    """Name-only wake acceptance (2026-12-03, review P0-1).

    "Pudgy, remind me ..." must work; a bare name must not.
    """

    def setUp(self):
        import pudgy_voice as pv
        self.pv = pv

    def test_name_then_command_is_accepted(self):
        self.assertTrue(self.pv.is_wake(
            "Pudgy remind me to call the dentist", allow_bare=True))
        self.assertTrue(self.pv.is_wake(
            "pudgy, what time is the meeting", allow_bare=True))

    def test_bare_name_still_rejected(self):
        # "Hey Pudgy" is NOT here: it already passes the prefix path (wake, but
        # an empty command, which the loop treats as "cancelled"). The bare
        # path must not accept a name with nothing after it.
        for t in ("Pudgy", "Pudgy?", ""):
            self.assertFalse(self.pv.is_wake(t, allow_bare=True), t)

    def test_background_speech_without_name_rejected(self):
        for t in ("Thank you very much.", "remind me to call the dentist",
                  "what time is it"):
            self.assertFalse(self.pv.is_wake(t, allow_bare=True), t)

    def test_default_stays_prefix_only(self):
        # Existing callers/tests keep the strict behaviour.
        self.assertFalse(self.pv.is_wake("Pudgy remind me to call the dentist"))
        self.assertTrue(self.pv.is_wake("Hey Pudgy"))


class TestNotifyUnwoken(unittest.TestCase):
    """Heard-but-not-woken Telegram notifier (2026-12-03, review P0-1)."""

    def setUp(self):
        import pudgy_voice as pv
        self.pv = pv
        pv.notify_reset()
        self._runner = pv._notify_runner
        self.sent: list[str] = []
        pv._notify_runner = self._fake

    def tearDown(self):
        self.pv._notify_runner = self._runner
        self.pv.notify_reset()

    def _fake(self, msg):
        self.sent.append(msg)
        return 0

    def test_fires_on_long_directed_segment(self):
        ok = self.pv.notify_unwoken(
            "Pudgy, remind me to call the dentist", 3.4)
        self.assertTrue(ok)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("remind me to call the dentist", self.sent[0])
        self.assertIn("no wake word", self.sent[0])

    def test_action_phrase_without_name_still_fires(self):
        self.assertTrue(self.pv.notify_unwoken("set a timer for noon", 3.0))
        self.assertEqual(len(self.sent), 1)

    def test_short_segment_does_not_fire(self):
        self.assertFalse(self.pv.notify_unwoken("Pudgy remind me", 1.0))
        self.assertEqual(self.sent, [])

    def test_rate_limit_suppresses_second_message(self):
        self.assertTrue(self.pv.notify_unwoken("Pudgy, remind me to call", 3.0))
        self.assertFalse(self.pv.notify_unwoken("Pudgy, set a timer", 3.0))
        self.assertEqual(len(self.sent), 1)

    def test_duplicate_text_is_dropped_after_rate_window(self):
        self.assertTrue(self.pv.notify_unwoken("Pudgy, remind me to call", 3.0))
        self.pv._notify_last -= self.pv.NOTIFY_RATE + 1   # leave the rate window
        self.assertFalse(self.pv.notify_unwoken("Pudgy, remind me to call", 3.0))
        self.assertEqual(len(self.sent), 1)

    def test_ordinary_chatter_does_not_fire(self):
        for t in ("Thank you very much.", "The next hearing is on January 25th."):
            self.assertFalse(self.pv.notify_unwoken(t, 4.0), t)
        self.assertEqual(self.sent, [])

    def test_runner_failure_is_swallowed(self):
        def boom(msg):
            raise RuntimeError("telegram down")
        self.pv._notify_runner = boom
        self.assertTrue(self.pv.notify_unwoken("Pudgy remind me", 3.0))


class TestEmptyCaptureCeiling(unittest.TestCase):
    def test_constant_is_two_seconds(self):
        import pudgy_voice as pv
        self.assertEqual(pv.CMD_EMPTY_MAX, 2.0)


class TestFollowupCue(unittest.TestCase):
    """U1 (2026-12-03): the ascending cue opens the follow-up window.

    Ordering contract, pinned here because it is invisible in the log when it
    breaks: chime("up") -> mic.mark() -> capture_command(start=that mark,
    followup=True), and the chime seconds land in timing["fup_chime"].
    No audio device: chime() and capture_command() are both replaced.
    """

    def setUp(self):
        import pudgy_voice as pv
        self.pv = pv
        self.events = []
        self.timing = {}

        class FakeMic:
            def __init__(self, events):
                self.events = events
                self.marks = 0

            def mark(self):
                self.marks += 1
                self.events.append(f"mark{self.marks}")
                return 1000 * self.marks

        self.mic = FakeMic(self.events)
        self._real_chime = pv.chime
        self._real_capture = pv.capture_command

    def tearDown(self):
        self.pv.chime = self._real_chime
        self.pv.capture_command = self._real_capture

    def _patch(self, chime_result=0, chime_raises=None):
        pv = self.pv
        events = self.events
        seen = {}

        def fake_chime(direction="up"):
            events.append(f"chime:{direction}")
            if chime_raises is not None:
                raise chime_raises
            return chime_result

        def fake_capture(mic, start, preseed=b"", followup=False):
            events.append("capture")
            seen["start"] = start
            seen["followup"] = followup
            return pv.Capture("", 0.0, 0.0, 0.0, False)

        pv.chime = fake_chime
        pv.capture_command = fake_capture
        return seen

    def test_up_chime_is_played_before_capture(self):
        seen = self._patch()
        self.pv.open_followup_window(self.mic, self.timing)

        self.assertEqual(self.events, ["chime:up", "mark1", "capture"])
        self.assertIn("fup_chime", self.timing)
        self.assertGreaterEqual(self.timing["fup_chime"], 0.0)
        # The window is timed from the cursor taken AFTER the cue, so the cue
        # audio is never the captured command and never eats FOLLOWUP_WINDOW.
        self.assertEqual(seen["start"], 1000)   # mark taken right after chime
        self.assertTrue(seen["followup"])

    def test_nonzero_chime_still_opens_the_window(self):
        seen = self._patch(chime_result=1)
        self.pv.open_followup_window(self.mic, self.timing)
        self.assertEqual(self.events, ["chime:up", "mark1", "capture"])
        self.assertEqual(seen["start"], 1000)
        self.assertIn("fup_chime", self.timing)

    def test_chime_exception_never_blocks_the_turn(self):
        seen = self._patch(chime_raises=RuntimeError("player gone"))
        self.pv.open_followup_window(self.mic, self.timing)
        self.assertEqual(self.events, ["chime:up", "mark1", "capture"])
        self.assertEqual(seen["start"], 1000)
        self.assertIn("fup_chime", self.timing)

    def test_timing_has_no_room_requirement(self):
        """timing is optional: open_followup_window must work with None."""
        self._patch()
        cap = self.pv.open_followup_window(self.mic, None)
        self.assertEqual(cap.text, "")
        self.assertEqual(self.events, ["chime:up", "mark1", "capture"])

    def test_fup_chime_renders_after_play(self):
        got = self.pv.fmt_timing({"fup_chime": 1.31, "play": 2.0,
                                  "cmd": 1.0})
        self.assertEqual(got, "timing: cmd=1.00 play=2.00 fup_chime=1.31")


# The 2026-12-02 latency additions live in their own module (this file was
# getting long); importing the classes here keeps
# `python3 -m unittest tests.test_voice_units` collecting all of them.
from tests.test_voice_latency import (  # noqa: E402
    AskWithAckTest, CaptureEndpointTest, FmtTimingTest, NeedsMoreSpeechTest)
# Stage 1 platform backends (2026-12-03): selection, pinned Linux argv, agent
# template + mock mode. Kept in its own module so this runner stays readable.
from tests.test_voice_backends import (  # noqa: E402
    AgentCommandTest, BackendCheckTest, BackendSelectionTest,
    DarwinArgvTest, LinuxArgvPinnedTest, SetBackendTest)
# Stage 2 dev dashboard (2026-12-03): pure render, LoopState, keys, and the
# --headless isolation guarantee (never imports pv_ui/curses).
from tests.test_voice_ui import (  # noqa: E402
    ControllerTest, HeadlessIsolationTest, LoopStateTest, MainUiLifecycleTest,
    RenderTest)

# Referenced so pyflakes stays clean; unittest collects them because they are
# bound in this module's namespace (that is what loadTestsFromModule scans).
_EXTRA_TEST_CASES = (NeedsMoreSpeechTest, FmtTimingTest, AskWithAckTest,
                     CaptureEndpointTest, BackendSelectionTest,
                     LinuxArgvPinnedTest, DarwinArgvTest, BackendCheckTest,
                     SetBackendTest, AgentCommandTest, RenderTest,
                     LoopStateTest, ControllerTest, HeadlessIsolationTest,
                     MainUiLifecycleTest)
