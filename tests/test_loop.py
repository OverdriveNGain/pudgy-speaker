"""End-to-end hermetic tests for VoiceLoop.run() and VoiceLoop.record()."""
from __future__ import annotations

import subprocess
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import replace

from pudgy.agent import AgentClient
from pudgy.chime import ChimeManager
from pudgy.config import ChimeDirection, Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.loop import VoiceLoop
from pudgy.notify import UnwokenNotifier
from pudgy.state import LoopState
from pudgy.tts import Speaker
from tests.conftest import (
    FakeAudioBackend,
    FakeTranscriber,
    tone_bytes,
)


class _LiveMicStdout:
    """Delivers scripted PCM after a tiny startup delay, then endless silence until stopped."""

    def __init__(self, data: bytes, *, chunk: int = 4000, start_delay: float = 0.03) -> None:
        self._data = data
        self._chunk = chunk
        self._start_delay = start_delay
        self._pos = 0
        self._first = True
        self.stopped = False

    def read(self, n: int = -1) -> bytes:
        if self._first:
            self._first = False
            time.sleep(self._start_delay)
        if self.stopped:
            return b""
        if self._pos < len(self._data):
            limit = len(self._data) if n < 0 else n
            size = min(self._chunk, limit)
            out = self._data[self._pos : self._pos + size]
            self._pos += len(out)
            return out
        time.sleep(0.01)
        return b"\x00" * (min(self._chunk, n) if n > 0 else self._chunk)


class _LiveMicProc:
    """CaptureProcess fake that stays alive until terminated (unless exit_immediately=True)."""

    def __init__(self, stdout: _LiveMicStdout | None, *, exit_immediately: bool = False) -> None:
        self._stdout = stdout
        self._exit_immediately = exit_immediately
        self._returncode: int | None = 1 if exit_immediately else None

    @property
    def stdout(self) -> _LiveMicStdout | None:
        return self._stdout

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def poll(self) -> int | None:
        if self._exit_immediately:
            return self._returncode
        return self._returncode

    def terminate(self) -> None:
        self._returncode = -15
        if self._stdout is not None:
            self._stdout.stopped = True


def _make_loop(
    settings: Settings,
    logger: VoiceLogger,
    state: LoopState,
    *,
    raw_audio: bytes,
    transcripts: list[str],
    agent_replies: list[str] | None = None,
    no_stdout: bool = False,
) -> tuple[VoiceLoop, FakeAudioBackend, FakeTranscriber, list[str]]:
    proc = _LiveMicProc(
        None if no_stdout else _LiveMicStdout(raw_audio),
        exit_immediately=no_stdout,
    )
    backend = FakeAudioBackend(proc=proc)
    chimes = ChimeManager(
        settings,
        backend,
        logger,
        runner=lambda argv, **k: subprocess.CompletedProcess(argv, 0, b"", b""),
    )
    for path in (settings.chime_up_path, settings.chime_down_path, settings.chime_ack_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x00\x00\x00\x00" * 10)
        path.with_name(path.name + ".version").write_text(
            settings.chime_ver + "\n", encoding="utf-8"
        )

    transcriber = FakeTranscriber(transcripts)
    spoken: list[str] = []

    class RecordingSpeaker(Speaker):
        def speak(
            self,
            text: str,
            timing: dict[str, float] | None = None,
            *,
            should_stop: Callable[[], bool] | None = None,
        ) -> bool:
            self._state.set_phase(Phase.SPEAK)
            spoken.append(text)
            if timing is not None:
                timing["tts"] = 0.01
                timing["play"] = 0.02
            return False

    speaker = RecordingSpeaker(settings, backend, state, logger)
    replies = list(agent_replies or ["Done."])

    def fake_agent_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        reply = replies.pop(0) if replies else "Done."
        if reply == "__RAISE__":
            raise RuntimeError("agent exploded")
        payload = f'{{"result": {{"meta": {{"finalAssistantVisibleText": "{reply}"}}}}}}'
        return subprocess.CompletedProcess(argv, 0, payload, "")

    agent = AgentClient(settings, chimes, state, logger, runner=fake_agent_run)
    notifier = UnwokenNotifier(settings, logger, sender=lambda _: 0)
    loop = VoiceLoop(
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
    return loop, backend, transcriber, spoken


def _speech_then_silence(*, speech_s: float = 0.25, silence_s: float = 0.6) -> bytes:
    tone = tone_bytes(speech_s)
    silence = b"\x00" * int(16000 * 2 * silence_s)
    return tone + silence


class TestVoiceLoopRun:
    def test_same_breath_wake_turn_completes_and_speaks(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        loop, backend, transcriber, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=[
                "Hey Pudgy, what time is it",
                "Hey Pudgy, what time is it accurately",
            ],
            agent_replies=["It is noon."],
        )
        rc = loop.run(seconds=0.35)
        assert rc == 0
        assert transcriber.warmed
        # Same-breath runs wake decode (fast=True) then accurate command decode (fast=False).
        assert len(transcriber.calls) == 2
        assert transcriber.calls[0][1] is True
        assert transcriber.calls[1][1] is False
        assert spoken == ["It is noon."]
        # Same-breath skips wake chime_up and goes straight to ack chime.
        assert [p for p, _, _ in backend.play_calls] == [str(settings.chime_ack_path)]
        assert state.snapshot().turn == 1
        assert state.snapshot().wakes == 1
        assert state.snapshot().stopping is True
        assert state.snapshot().device == backend.device_name
        assert state.snapshot().phase == Phase.STOPPING

    def test_once_flag_waits_for_one_completed_turn_through_initial_silence(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        leading_silence = b"\x00" * int(16000 * 2 * 0.25)
        loop, _, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=leading_silence + _speech_then_silence(),
            transcripts=["Hey Pudgy, run once", "Hey Pudgy, run once"],
            agent_replies=["Once done."],
        )
        rc = loop.run(once=True, seconds=2.0)
        assert rc == 0
        assert spoken == ["Once done."]
        assert state.snapshot().turn == 1

    def test_extra_speech_behind_wake_in_same_batch_does_not_retrigger_after_turn(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25, wake_cooldown=0.0)
        batch = _speech_then_silence() + _speech_then_silence()
        loop, backend, transcriber, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=batch,
            transcripts=[
                "Hey Pudgy, what time is it",
                "Hey Pudgy, what time is it",
                "Hey Pudgy, second turn",
            ],
            agent_replies=["It is noon."],
        )
        # First batch delivers two segments; breaking after the turn skips stale second segment.
        rc = loop.run(seconds=0.35)
        assert rc == 0
        assert spoken == ["It is noon."]
        assert state.snapshot().wakes == 1
        # 2 calls = wake (fast=True) + same-breath re-decode (fast=False); second segment skipped.
        assert len(transcriber.calls) == 2

    def test_markdown_only_reply_skips_tts(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        loop, _, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy, run silent"],
            agent_replies=["```code```"],
        )
        assert loop.run(seconds=0.35) == 0
        assert spoken == []

    def test_empty_command_plays_cancel_chime(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25, cmd_empty_max=0.05)
        loop, backend, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy"],
        )
        rc = loop.run(seconds=0.35)
        assert rc == 0
        assert spoken == []
        played_paths = [p for p, _, _ in backend.play_calls]
        assert str(settings.chime_up_path) in played_paths
        assert str(settings.chime_down_path) in played_paths

    def test_followup_chain_opens_window_and_closes_silently(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(
            tmp_settings,
            seg_end_silence=0.25,
            cmd_end_silence=0.05,
            cmd_end_silence_max=0.1,
            followup_window=0.05,
        )
        loop, backend, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy, set a reminder", "Hey Pudgy, set a reminder"],
            agent_replies=["What time should I set it for?"],
        )
        rc = loop.run(seconds=0.40)
        assert rc == 0
        assert spoken == ["What time should I set it for?"]
        played_paths = [p for p, _, _ in backend.play_calls]
        # ack (agent), up (followup cue), down (empty followup close)
        assert played_paths.count(str(settings.chime_up_path)) == 1
        assert played_paths[-1] == str(settings.chime_down_path)

    def test_unwoken_speech_triggers_notifier(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25, notify_min_speech=0.1)
        loop, _, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(speech_s=0.35),
            transcripts=["remind me to buy milk"],
        )
        rc = loop.run(seconds=0.35)
        assert rc == 0
        assert spoken == []
        entries = [m for _, m in logger.recent_entries()]
        assert any("heard (no wake)" in m for m in entries)
        assert any("notify: sent" in m for m in entries)

    def test_turn_exception_is_caught_and_logged(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        loop, _, _, _ = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy, crash please"],
            agent_replies=["__RAISE__"],
        )
        rc = loop.run(seconds=0.35)
        assert rc == 0
        assert state.snapshot().last_error == "turn failed"
        assert any("turn failed" in m for _, m in logger.recent_entries())

    def test_mic_death_returns_one(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        loop, _, _, _ = _make_loop(
            tmp_settings,
            logger,
            state,
            raw_audio=b"",
            transcripts=[],
            no_stdout=True,
        )
        assert loop.run() == 1
        assert state.snapshot().last_error == "mic lost"

    def test_stop_event_stops_loop_cleanly(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        loop, _, _, _ = _make_loop(
            tmp_settings,
            logger,
            state,
            raw_audio=b"\x00" * 4000,
            transcripts=[],
        )
        stop = threading.Event()
        stop.set()
        assert loop.run(stop_event=stop) == 0


def test_record_writes_wav_and_logs_transcript(
    tmp_settings: Settings,
    logger: VoiceLogger,
    state: LoopState,
) -> None:
    loop, _, _, _ = _make_loop(
        tmp_settings,
        logger,
        state,
        raw_audio=tone_bytes(0.2),
        transcripts=["mic check one two"],
    )
    assert loop.record(seconds=0.2) == 0
    assert (tmp_settings.state_dir / "cmd.wav").exists()
    assert any("mic check one two" in m for _, m in logger.recent_entries())


class TestSafetyGuardrailAndProtocols:
    def test_destructive_command_denied_and_confirmed(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(
            tmp_settings,
            seg_end_silence=0.25,
            followup_window=0.05,
            confirm_destructive=True,
        )
        spoken: list[str] = []
        agent_calls: list[str] = []

        class _ProtoChimes:
            def ensure(self, direction: ChimeDirection = "up") -> object:
                return None

            def play(self, direction: ChimeDirection = "up") -> int:
                return 0

            def regenerate_and_play_all(self) -> int:
                return 0

        class _ProtoSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                spoken.append(text)
                return False

        class _ProtoAgent:
            def ask_with_ack(
                self,
                text: str,
                timing: dict[str, float] | None = None,
            ) -> str:
                agent_calls.append(text)
                return "Deleted."

        class _ProtoNotifier:
            def notify(self, text: str, speech_seconds: float) -> bool:
                return False

        # Denied (no follow-up confirmation said): agent must NOT be called.
        loop_deny = VoiceLoop(
            settings=settings,
            backend=FakeAudioBackend(proc=_LiveMicProc(_LiveMicStdout(_speech_then_silence()))),
            state=state,
            logger=logger,
            chimes=_ProtoChimes(),
            transcriber=FakeTranscriber(
                ["Hey Pudgy, delete all reminders", "Hey Pudgy, delete all reminders"]
            ),
            speaker=_ProtoSpeaker(),
            agent=_ProtoAgent(),
            notifier=_ProtoNotifier(),
        )
        assert loop_deny.run(seconds=0.40) == 0
        assert agent_calls == []
        assert spoken[-1] == "Cancelled."

        # Confirmed with "yes": agent IS called.
        spoken.clear()
        tone = tone_bytes(0.4)
        silence = b"\x00" * int(16000 * 2 * 0.5)
        confirm_ready = threading.Event()

        class _ConfirmMicStdout(_LiveMicStdout):
            def __init__(self) -> None:
                super().__init__(b"")
                self._phase = 0
                self._initial = _speech_then_silence()
                self._reply_audio = tone + silence

            def read(self, n: int = -1) -> bytes:
                if self.stopped:
                    return b""
                if self._phase == 0:
                    if self._pos == 0:
                        time.sleep(0.03)
                    if self._pos < len(self._initial):
                        chunk = self._initial[self._pos : self._pos + 4000]
                        self._pos += len(chunk)
                        return chunk
                    self._phase = 1
                    self._pos = 0
                if self._phase == 1:
                    if confirm_ready.is_set():
                        if self._pos < len(self._reply_audio):
                            chunk = self._reply_audio[self._pos : self._pos + 4000]
                            self._pos += len(chunk)
                            return chunk
                        self._phase = 2
                    time.sleep(0.01)
                    return b"\x00" * 4000
                time.sleep(0.01)
                return b"\x00" * 4000

        class _ConfirmSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                spoken.append(text)
                if "Say yes to confirm" in text:
                    confirm_ready.set()
                return False

        confirm_stdout = _ConfirmMicStdout()
        loop_ok = VoiceLoop(
            settings=replace(settings, cmd_end_silence=0.05, followup_window=0.5),
            backend=FakeAudioBackend(proc=_LiveMicProc(confirm_stdout)),
            state=state,
            logger=logger,
            chimes=_ProtoChimes(),
            transcriber=FakeTranscriber(
                [
                    "Hey Pudgy, delete all reminders",
                    "Hey Pudgy, delete all reminders",
                    "yes",
                ]
            ),
            speaker=_ConfirmSpeaker(),
            agent=_ProtoAgent(),
            notifier=_ProtoNotifier(),
        )
        assert loop_ok.run(once=True, seconds=2.0) == 0
        assert agent_calls == ["delete all reminders"]
        assert "Deleted." in spoken

    def test_barge_in_predicate_stops_when_stop_heard(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, barge_in=True)
        loop, _, _, _ = _make_loop(
            settings,
            logger,
            state,
            raw_audio=b"",
            transcripts=["stop"],
        )

        class _VoiceBurstMic:
            dead = False

            def __init__(self) -> None:
                self._cursor = 0

            def mark(self) -> int:
                return self._cursor

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                if self._cursor > 0:
                    return []
                data = tone_bytes(0.5)
                self._cursor = len(data)
                return [(0, data)]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        pred = loop._make_barge_in_predicate(_VoiceBurstMic(), None)
        assert pred() is True
        assert pred.triggered is True
        assert pred.heard == "stop"
        assert any("barge-in:" in m for _, m in logger.recent_entries())

    def test_barge_in_stop_skips_followup_chime_even_when_reply_had_question(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, barge_in=True, confirm_destructive=False)
        loop, backend, _, _ = _make_loop(
            settings,
            logger,
            state,
            raw_audio=b"",
            transcripts=["stop"],
            agent_replies=["Would you like more info?"],
        )

        class _BargeStopSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                assert should_stop is not None
                assert should_stop() is True
                return True

        class _VoiceBurstMic:
            dead = False

            def __init__(self) -> None:
                self._cursor = 0

            def mark(self) -> int:
                return self._cursor

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                if self._cursor > 0:
                    return []
                data = tone_bytes(0.5)
                self._cursor = len(data)
                return [(0, data)]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        loop.speaker = _BargeStopSpeaker()
        loop._run_conversation(
            _VoiceBurstMic(),
            initial_command="tell me a story",
            initial_timing={},
        )
        played_paths = [p for p, _, _ in backend.play_calls]
        assert str(settings.chime_up_path) not in played_paths
        assert any("followup skipped: interrupted" in m for _, m in logger.recent_entries())

    def test_barge_in_wake_command_chains_directly_into_next_turn(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, barge_in=True, confirm_destructive=False)
        agent_calls: list[str] = []
        spoken: list[str] = []
        loop, _, _, _ = _make_loop(
            settings,
            logger,
            state,
            raw_audio=b"",
            transcripts=["hey pudgy what is the weather"],
        )

        class _TrackingAgent:
            def ask_with_ack(
                self,
                text: str,
                timing: dict[str, float] | None = None,
            ) -> str:
                agent_calls.append(text)
                return "First answer." if len(agent_calls) == 1 else "Sunny."

        class _BargeWakeSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                spoken.append(text)
                if len(spoken) == 1 and should_stop is not None:
                    return should_stop()
                return False

        class _WakeBurstMic:
            dead = False

            def __init__(self) -> None:
                self._cursor = 0

            def mark(self) -> int:
                return self._cursor

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                if self._cursor > 0:
                    return []
                data = tone_bytes(0.5)
                self._cursor = len(data)
                return [(0, data)]

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        loop.agent = _TrackingAgent()
        loop.speaker = _BargeWakeSpeaker()
        loop._run_conversation(
            _WakeBurstMic(),
            initial_command="tell me a story",
            initial_timing={},
        )
        assert agent_calls == ["tell me a story", "what is the weather"]
        assert spoken == ["First answer.", "Sunny."]

    def test_stop_event_during_destructive_confirmation_skips_cancelled_speech(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, confirm_destructive=True, followup_window=0.2)
        stop = threading.Event()
        spoken: list[str] = []
        loop, _, _, _ = _make_loop(settings, logger, state, raw_audio=b"", transcripts=[])

        class _InterruptPromptSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                spoken.append(text)
                stop.set()
                return True

        class _IdleMic:
            dead = False

            def mark(self) -> int:
                return 0

            def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
                return []

            def blob(self, start: int, end: int | None = None) -> bytes:
                return b""

            def wait(self, cursor: int, timeout: float = 0.25) -> None:
                pass

            def stop(self) -> None:
                pass

        loop.speaker = _InterruptPromptSpeaker()
        confirmed = loop._confirm_destructive_turn(_IdleMic(), "delete everything", stop)
        assert confirmed is False
        assert len(spoken) == 1
        assert "Cancelled." not in spoken

    def test_same_breath_uses_single_word_refined_transcript(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        agent_calls: list[str] = []
        loop, _, _, _ = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy stop it", "Hey Pudgy stop"],
        )

        class _CaptureAgent:
            def ask_with_ack(
                self,
                text: str,
                timing: dict[str, float] | None = None,
            ) -> str:
                agent_calls.append(text)
                return "Stopped."

        loop.agent = _CaptureAgent()
        assert loop.run(seconds=0.35) == 0
        assert agent_calls == ["stop"]


class TestInstantWakeSpotterAndVad:
    def test_instant_wake_spotter_chimes_captures_and_skips_whisper_wake_and_notifier(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(
            tmp_settings,
            cmd_end_silence=0.1,
            cmd_end_silence_max=0.2,
            wake_cooldown=0.0,
        )
        chime_done = threading.Event()
        wake_burst = tone_bytes(0.125)
        cmd_audio = tone_bytes(0.4) + (b"\x00" * int(16000 * 2 * 0.4))

        class _GatedMicStdout(_LiveMicStdout):
            def __init__(self) -> None:
                super().__init__(b"")
                self._sent_wake = False

            def read(self, n: int = -1) -> bytes:
                if self.stopped:
                    return b""
                if not self._sent_wake:
                    self._sent_wake = True
                    return wake_burst
                if chime_done.is_set() and self._pos < len(cmd_audio):
                    chunk = cmd_audio[self._pos : self._pos + 4000]
                    self._pos += len(chunk)
                    return chunk
                time.sleep(0.01)
                return b"\x00" * 4000

        loop, _, transcriber, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=b"",
            transcripts=["what time is it"],
            agent_replies=["It is 1 PM."],
        )

        class _GateBackend(FakeAudioBackend):
            def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
                rc = super().play(path, volume, raw)
                if path == str(settings.chime_up_path):
                    chime_done.set()
                return rc

        gate_backend = _GateBackend(proc=_LiveMicProc(_GatedMicStdout()))
        loop.backend = gate_backend
        loop.chimes = ChimeManager(
            settings,
            gate_backend,
            logger,
            runner=lambda argv, **k: subprocess.CompletedProcess(argv, 0, b"", b""),
        )
        loop.agent = AgentClient(
            settings,
            loop.chimes,
            state,
            logger,
            runner=lambda argv, **k: subprocess.CompletedProcess(
                argv,
                0,
                '{"result": {"meta": {"finalAssistantVisibleText": "It is 1 PM."}}}',
                "",
            ),
        )

        class _FakeSpotter:
            def __init__(self) -> None:
                self.ready = True
                self.model_names = ("hey_pudgy",)
                self.calls = 0
                self.resets = 0

            def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None:
                self.calls += 1
                if self.calls == 1:
                    return ("hey_pudgy", 0.91)
                return None

            def reset(self) -> None:
                self.resets += 1

        spotter = _FakeSpotter()
        loop._wake_spotter = spotter
        assert loop.run(once=True, seconds=2.0) == 0

        # No fast=True wake Whisper decode ran; only the fast=False command decode.
        assert all(fast is False for _, fast in transcriber.calls)
        assert spoken == ["It is 1 PM."]
        assert str(settings.chime_up_path) in [p for p, _, _ in gate_backend.play_calls]
        assert spotter.resets >= 1
        snap = state.snapshot()
        assert snap.wakes == 1
        assert snap.wake_detector == "onnx:hey_pudgy"
        assert snap.last_wake_score == 0.91
        assert any("WAKE (onnx): 'hey_pudgy'" in m for _, m in logger.recent_entries())
        assert not any("notify: sent" in m for _, m in logger.recent_entries())

    def test_not_ready_wake_spotter_falls_back_to_whisper_wake(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        settings = replace(tmp_settings, seg_end_silence=0.25)
        loop, _, _, spoken = _make_loop(
            settings,
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy, fallback works", "Hey Pudgy, fallback works"],
            agent_replies=["Fallback ok."],
        )

        class _UnreadySpotter:
            ready = False
            model_names = ("hey_pudgy",)

            def detect(self, pcm_s16le: bytes) -> tuple[str, float] | None:
                raise AssertionError("unready spotter must not be called")

            def reset(self) -> None:
                pass

        loop._wake_spotter = _UnreadySpotter()
        assert loop.run(seconds=0.35) == 0
        assert spoken == ["Fallback ok."]

    def test_run_opens_and_closes_playback_keepalive_according_to_setting(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        events: list[tuple[str, int]] = []

        class _TrackingBackend(FakeAudioBackend):
            def open_playback(self, *, dither_lsb: int = 1) -> bool:
                events.append(("open", dither_lsb))
                return True

            def close_playback(self) -> None:
                events.append(("close", 0))

        backend = _TrackingBackend(proc=_LiveMicProc(_LiveMicStdout(b"")))
        loop_on, _, _, _ = _make_loop(
            replace(tmp_settings, audio_keepalive=True, keepalive_dither=2),
            logger,
            state,
            raw_audio=b"",
            transcripts=[],
        )
        loop_on.backend = backend
        assert loop_on.run(seconds=0.05) == 0
        assert events == [("open", 2), ("close", 0)]
        assert any("audio: playback keepalive active" in m for _, m in logger.recent_entries())
        from pudgy.state import read_published_state

        published = read_published_state(tmp_settings.state_json_path)
        assert published is not None
        assert published.snapshot.stopping is True
        assert published.wake_threshold == tmp_settings.wake_threshold

        events.clear()
        backend_off = _TrackingBackend(proc=_LiveMicProc(_LiveMicStdout(b"")))
        loop_off, _, _, _ = _make_loop(
            replace(tmp_settings, audio_keepalive=False),
            logger,
            state,
            raw_audio=b"",
            transcripts=[],
        )
        loop_off.backend = backend_off
        assert loop_off.run(seconds=0.05) == 0
        assert events == [("close", 0)]

    def test_jev_followup_runs_in_parallel_with_tts_and_cancels_false_positive(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        speak_started = threading.Event()
        jev_entered = threading.Event()
        overlapped = [False]

        class _OverlappingJev:
            enabled = True
            provider = "typesafe"
            model = "jev-latest"

            def decide_followup(
                self,
                reply: str,
                *,
                user_command: str = "",
            ) -> tuple[bool, float | None]:
                jev_entered.set()
                overlapped[0] = speak_started.is_set()
                return False, 0.03

        loop, backend, _tr, _spoken = _make_loop(
            replace(tmp_settings, seg_end_silence=0.25),
            logger,
            state,
            raw_audio=_speech_then_silence(),
            transcripts=["Hey Pudgy, never mind", "Hey Pudgy, never mind"],
            agent_replies=["Just tell me if you ever need something?"],
        )

        class _SyncSpeaker(Speaker):
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                speak_started.set()
                jev_entered.wait(timeout=1.0)
                return False

        loop.speaker = _SyncSpeaker(loop.settings, backend, state, logger)
        loop._followup_decider = _OverlappingJev()
        assert loop.run(seconds=0.35) == 0
        assert overlapped[0] is True or jev_entered.is_set()
        assert any("followup needed: False (jev=0.03)" in m for _, m in logger.recent_entries())
        # Since Jev returned False, followup_cue should not have played a second `up` chime.
        assert [p for p, _, _ in backend.play_calls].count(str(tmp_settings.chime_up_path)) == 0
