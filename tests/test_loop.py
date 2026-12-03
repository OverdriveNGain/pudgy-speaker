"""End-to-end hermetic tests for VoiceLoop.run() and VoiceLoop.record()."""
from __future__ import annotations

import subprocess
import threading
import time
import wave
from dataclasses import replace

from pudgy.agent import AgentClient
from pudgy.chime import ChimeManager
from pudgy.config import Phase, Settings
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
        def speak(self, text: str, timing: dict[str, float] | None = None) -> None:
            self._state.set_phase(Phase.SPEAK)
            spoken.append(text)
            if timing is not None:
                timing["tts"] = 0.01
                timing["play"] = 0.02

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
