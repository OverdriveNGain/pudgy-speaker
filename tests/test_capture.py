"""Tests for command capture endpoint guard and follow-up cue ordering."""
from __future__ import annotations

import threading
import time
from dataclasses import replace

from pudgy.audio import AudioSource, SpeechDetectorProto
from pudgy.capture import capture_command, followup_cue, open_followup_window
from pudgy.config import ChimeDirection, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from tests.conftest import FakeChimePlayer, FakeTranscriber, ScriptedMic, tone_bytes


def _speech_mic(chunks: int = 4) -> ScriptedMic:
    tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]
    assert len(tone) == 4000
    return ScriptedMic([tone] * chunks)


class TestCaptureCommand:
    def test_complete_transcript_decodes_once(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_end_silence=0.05,
            cmd_end_silence_max=0.25,
            cmd_max=0.5,
        )
        tr = FakeTranscriber(["set a timer for noon"])
        cap = capture_command(
            _speech_mic(),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
        )
        assert cap.text == "set a timer for noon"
        assert not cap.extended
        assert len(tr.calls) == 1

    def test_dangling_transcript_extends_once(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_end_silence=0.05,
            cmd_end_silence_max=0.25,
            cmd_max=0.5,
        )
        tr = FakeTranscriber(["set a timer for", "set a timer for noon"])
        cap = capture_command(
            _speech_mic(),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
        )
        assert cap.text == "set a timer for noon"
        assert cap.extended
        assert len(tr.calls) == 2

    def test_still_incomplete_at_cap_is_accepted(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_end_silence=0.05,
            cmd_end_silence_max=0.25,
            cmd_max=0.5,
        )
        tr = FakeTranscriber(["remind me to", "remind me to"])
        cap = capture_command(
            _speech_mic(),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
        )
        assert cap.text == "remind me to"
        assert cap.extended
        assert len(tr.calls) == 2

    def test_preseed_audio_is_included(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_end_silence=0.05,
            cmd_end_silence_max=0.25,
            cmd_max=0.5,
        )
        tone = tone_bytes(0.5)[:4000 * 4]
        tr = FakeTranscriber(["preseeded command"])
        cap = capture_command(
            ScriptedMic([]),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
            preseed=tone,
        )
        assert cap.text == "preseeded command"
        assert cap.speech > 0

    def test_empty_capture_ceiling_and_followup_silence(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        assert tmp_settings.cmd_empty_max == 2.0

        now = [0.0]

        class EmptyMic(AudioSource):
            dead = False

            def mark(self) -> int:
                return 0

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                return []

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                now[0] += 0.5

            def stop(self) -> None:
                pass

        tr = FakeTranscriber(["unused"])
        cap = capture_command(
            EmptyMic(),
            0,
            settings=tmp_settings,
            transcriber=tr,
            state=state,
            logger=logger,
            followup=False,
            clock=lambda: now[0],
        )
        assert cap.text == ""
        assert tr.calls == []
        assert any("command: empty" in msg for _, msg in logger.recent_entries())

        now[0] = 0.0
        fup = capture_command(
            EmptyMic(),
            0,
            settings=tmp_settings,
            transcriber=tr,
            state=state,
            logger=logger,
            followup=True,
            clock=lambda: now[0],
        )
        assert fup.text == ""
        assert fup.waited > tmp_settings.followup_window

    def test_streaming_silence_respects_empty_ceiling_and_mic_death(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        now = [0.0]

        class StreamingSilenceMic(AudioSource):
            def __init__(self) -> None:
                self.dead = False
                self._cursor = 0

            def mark(self) -> int:
                return self._cursor

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                now[0] += 0.5
                pair = (self._cursor, b"\x00" * 4000)
                self._cursor += 4000
                return [pair]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        tr = FakeTranscriber(["unused"])
        cap = capture_command(
            StreamingSilenceMic(),
            0,
            settings=tmp_settings,
            transcriber=tr,
            state=state,
            logger=logger,
            clock=lambda: now[0],
        )
        assert cap.text == ""
        assert cap.waited < tmp_settings.cmd_max
        assert tr.calls == []

        dead_mic = ScriptedMic([])
        dead_mic.dead = True

        class DeadMic(AudioSource):
            dead = True

            def mark(self) -> int:
                return 0

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                return []

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                raise AssertionError("dead mic must not wait")

            def stop(self) -> None:
                pass

        cap_dead = capture_command(
            DeadMic(),
            0,
            settings=tmp_settings,
            transcriber=tr,
            state=state,
            logger=logger,
        )
        assert cap_dead.text == ""

    def test_preseed_trailing_silence_does_not_prematurely_close_and_stop_event_aborts(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, cmd_end_silence=0.25, cmd_end_silence_max=0.4, cmd_max=2.0)
        tone = tone_bytes(0.4)
        trailing_silence = b"\x00" * 16000  # 0.5s > cmd_end_silence inside preseed
        tr = FakeTranscriber(["full post-chime command"])
        # Mic delivers 1 more speech chunk after chime, then silence -> must still wait for it.
        cap = capture_command(
            _speech_mic(chunks=1),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
            preseed=tone + trailing_silence,
        )
        assert cap.text == "full post-chime command"
        assert cap.speech > 0.4

        stop = threading.Event()
        stop.set()
        aborted = capture_command(
            _speech_mic(chunks=4),
            0,
            settings=settings,
            transcriber=FakeTranscriber(["should not decode"]),
            state=state,
            logger=logger,
            stop_event=stop,
        )
        assert aborted.text == ""

    def test_stop_event_mid_speech_skips_whisper_decode(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, cmd_end_silence=0.5, cmd_max=5.0)
        stop = threading.Event()
        tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]

        class _MidStopMic(AudioSource):
            dead = False

            def __init__(self) -> None:
                self._cursor = 0

            def mark(self) -> int:
                return self._cursor

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                pair = (self._cursor, tone)
                self._cursor += len(tone)
                stop.set()
                return [pair]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        tr = FakeTranscriber(["should not run"])
        cap = capture_command(
            _MidStopMic(),
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
            stop_event=stop,
        )
        assert cap.text == ""
        assert tr.calls == []

    def test_custom_speech_detector_ignores_loud_non_speech_noise(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_empty_max=0.05,
            cmd_end_silence=0.05,
            cmd_max=0.5,
        )
        now = [0.0]
        tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]

        class _RejectNoiseDetector(SpeechDetectorProto):
            def __init__(self, accept: bool) -> None:
                self._accept = accept
                self.reset_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def is_speech(self, data: bytes, level: float) -> bool:
                return self._accept

        class _TimedNoiseMic(AudioSource):
            dead = False

            def __init__(self) -> None:
                self._pos = 0

            def mark(self) -> int:
                return self._pos * 4000

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                now[0] += 0.1
                idx = self._pos
                self._pos += 1
                data = tone if idx < 2 else (b"\x00" * 4000)
                return [(idx * 4000, data)]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        rejector = _RejectNoiseDetector(accept=False)
        tr_skip = FakeTranscriber(["should not decode"])
        cap_noise = capture_command(
            _TimedNoiseMic(),
            0,
            settings=settings,
            transcriber=tr_skip,
            state=state,
            logger=logger,
            speech_detector=rejector,
            clock=lambda: now[0],
        )
        assert rejector.reset_calls == 1
        assert cap_noise.text == ""
        assert tr_skip.calls == []

        now[0] = 0.0
        acceptor = _RejectNoiseDetector(accept=True)
        tr_ok = FakeTranscriber(["set a timer"])
        cap_voice = capture_command(
            _TimedNoiseMic(),
            0,
            settings=settings,
            transcriber=tr_ok,
            state=state,
            logger=logger,
            speech_detector=acceptor,
            clock=lambda: now[0],
        )
        assert cap_voice.text == "set a timer"


class TestFollowupCueOrdering:
    def test_up_chime_strictly_precedes_mark_and_capture(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        events: list[str] = []

        class RecordingMic(AudioSource):
            dead = False

            def __init__(self) -> None:
                self._marks = 0
                self._chunks_returned = False

            def mark(self) -> int:
                self._marks += 1
                events.append(f"mark{self._marks}")
                return 1000 * self._marks

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                events.append(f"next:{cursor}")
                return []

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        settings = replace(tmp_settings, followup_window=0.0)
        chime = FakeChimePlayer(on_play=lambda d: events.append(f"chime:{d}"))
        timing: dict[str, float] = {}
        cap = open_followup_window(
            RecordingMic(),
            settings=settings,
            chime=chime,
            transcriber=FakeTranscriber(),
            state=state,
            logger=logger,
            timing=timing,
        )
        assert cap.text == ""
        assert events[:3] == ["chime:up", "mark1", "next:1000"]
        assert "fup_chime" in timing

    def test_chime_failure_or_nonzero_never_blocks_window(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        mic = ScriptedMic([])
        timing: dict[str, float] = {}
        chime_err = FakeChimePlayer(raises=RuntimeError("player gone"))
        cursor = followup_cue(mic, chime_err, logger, timing=timing)
        assert cursor == 0
        assert "fup_chime" in timing
        assert any("followup chime failed" in m for _, m in logger.recent_entries())

        def just_ok(_d: ChimeDirection) -> None:
            return None

        cursor2 = followup_cue(mic, FakeChimePlayer(rc=1, on_play=just_ok), logger, timing=None)
        assert cursor2 == 0

    def test_open_followup_window_with_stop_event_set_skips_chime(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        stop = threading.Event()
        stop.set()
        chime = FakeChimePlayer()
        cap = open_followup_window(
            ScriptedMic([]),
            settings=tmp_settings,
            chime=chime,
            transcriber=FakeTranscriber(),
            state=state,
            logger=logger,
            stop_event=stop,
        )
        assert cap.text == ""
        assert chime.played == []


class TestTurnAndMultiPauseCapture:
    def test_multi_pause_resets_extension_budget_and_filler_cancels(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]
        silence = b"\x00" * 4000
        # 1) speech (0.5s) + pause (0.75s) -> Whisper decodes "um..." -> extends
        # 2) user resumes (0.375s) + pause (0.75s) -> resets budget -> "set a timer for" -> extends
        # 3) user resumes (0.375s) + pause (0.75s+) -> "set a timer for 5 minutes" -> done
        mic = ScriptedMic(
            [tone] * 4
            + [silence] * 6
            + [tone] * 3
            + [silence] * 6
            + [tone] * 3
        )
        settings = replace(
            tmp_settings,
            cmd_min_speech=0.35,
            cmd_end_silence=0.70,
            cmd_end_silence_max=1.50,
            cmd_max=10.0,
        )
        tr = FakeTranscriber(["um...", "set a timer for", "set a timer for 5 minutes"])
        cap = capture_command(mic, 0, settings=settings, transcriber=tr, state=state, logger=logger)
        assert cap.text == "set a timer for 5 minutes"
        assert cap.extended is True
        assert len(tr.calls) == 3

        # Filler-only final command cancels instead of querying the agent; "Okay." passes.
        short_cfg = replace(
            tmp_settings,
            cmd_end_silence=0.1,
            cmd_end_silence_max=0.25,
            cmd_max=1.0,
        )
        tr_filler = FakeTranscriber(["Um."])
        cap_filler = capture_command(
            _speech_mic(),
            0,
            settings=short_cfg,
            transcriber=tr_filler,
            state=state,
            logger=logger,
        )
        assert cap_filler.text == ""
        assert any("filler-only" in m for _, m in logger.recent_entries())

        tr_ok = FakeTranscriber(["Okay."])
        cap_ok = capture_command(
            _speech_mic(),
            0,
            settings=short_cfg,
            transcriber=tr_ok,
            state=state,
            logger=logger,
        )
        assert cap_ok.text == "Okay."

    def test_smart_turn_early_close_and_hold_open_and_text_safety_net(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        class _FakeTurn:
            def __init__(self, probs: list[float]) -> None:
                self._probs = list(probs)
                self.calls = 0

            @property
            def ready(self) -> bool:
                return True

            def predict_end_of_turn(self, pcm_s16le: bytes) -> float | None:
                self.calls += 1
                return self._probs.pop(0) if len(self._probs) > 1 else self._probs[0]

        tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]
        silence = b"\x00" * 4000
        base = replace(
            tmp_settings,
            cmd_min_speech=0.35,
            turn_pause_check=0.50,
            cmd_end_silence=1.20,
            cmd_end_silence_max=2.00,
            cmd_max=5.0,
        )

        # 1) Prosody says done (0.92) at 0.5s pause -> closes immediately without waiting 1.2s.
        tr1 = FakeTranscriber(["Turn off the fan."])
        td1 = _FakeTurn([0.92])
        cap1 = capture_command(
            ScriptedMic([tone] * 4 + [silence] * 20),
            0,
            settings=base,
            transcriber=tr1,
            state=state,
            logger=logger,
            turn_detector=td1,
        )
        assert cap1.text == "Turn off the fan."
        assert cap1.turn_prob == 0.92
        assert cap1.extended is False
        assert td1.calls == 1
        assert len(tr1.calls) == 1

        # 2) Prosody says mid-thought (0.12) at 0.5s pause -> holds open WITHOUT early Whisper,
        # then user finishes speaking and second Smart Turn check closes cleanly!
        tr2 = FakeTranscriber(["Turn off the living room lamp."])
        td2 = _FakeTurn([0.12, 0.88])
        cap2 = capture_command(
            ScriptedMic([tone] * 4 + [silence] * 6 + [tone] * 3),
            0,
            settings=base,
            transcriber=tr2,
            state=state,
            logger=logger,
            turn_detector=td2,
        )
        assert cap2.text == "Turn off the living room lamp."
        assert cap2.extended is True
        assert td2.calls == 2
        assert len(tr2.calls) == 1  # mid-thought pause skipped early Whisper!

        # 3) Prosody says done (0.85), but Level 1 text guard catches dangling "for" -> extends!
        tr3 = FakeTranscriber(["set a timer for", "set a timer for noon"])
        td3 = _FakeTurn([0.85])
        cap3 = capture_command(
            _speech_mic(chunks=4),
            0,
            settings=base,
            transcriber=tr3,
            state=state,
            logger=logger,
            turn_detector=td3,
        )
        assert cap3.text == "set a timer for noon"
        assert cap3.extended is True
        assert len(tr3.calls) == 2

    def test_ack_chime_overlaps_stt_and_plays_once_on_extension(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        events: list[str] = []

        class _SlowTranscriber(FakeTranscriber):
            def transcribe(self, raw: bytes, *, fast: bool = False) -> str:
                events.append("stt_start")
                time.sleep(0.06)
                out = super().transcribe(raw, fast=fast)
                events.append("stt_end")
                return out

        def on_play(_dir: ChimeDirection) -> None:
            events.append("ack_start")
            time.sleep(0.06)
            events.append("ack_end")

        tone = tone_bytes(4000 / (16000 * 2), 440)[:4000]
        silence = b"\x00" * 4000
        mic = ScriptedMic([tone] * 4 + [silence] * 6 + [tone] * 3)
        settings = replace(
            tmp_settings,
            cmd_min_speech=0.35,
            cmd_end_silence=0.20,
            cmd_end_silence_max=0.60,
            cmd_max=5.0,
        )
        tr = _SlowTranscriber(["set a timer for", "set a timer for noon"])
        chime = FakeChimePlayer(rc=0, on_play=on_play)
        cap = capture_command(
            mic,
            0,
            settings=settings,
            transcriber=tr,
            state=state,
            logger=logger,
            ack_chime=chime,
        )
        assert cap.text == "set a timer for noon"
        assert chime.played == ["ack"]  # played only once despite extension!
        assert cap.ack_seconds is not None and cap.ack_seconds >= 0.05
        assert cap.ack_overlap is not None and cap.ack_overlap > 0.0
        assert events.index("ack_start") < events.index("stt_end")
        assert events.index("stt_start") < events.index("ack_end")

        # Exception inside ack_chime never breaks command capture.
        bad_chime = FakeChimePlayer(raises=RuntimeError("speaker offline"))
        cap_err = capture_command(
            _speech_mic(),
            0,
            settings=settings,
            transcriber=FakeTranscriber(["hello world"]),
            state=state,
            logger=logger,
            ack_chime=bad_chime,
        )
        assert cap_err.text == "hello world"
        assert cap_err.ack_seconds is not None
        assert any("ack chime failed" in msg for _, msg in logger.recent_entries())
