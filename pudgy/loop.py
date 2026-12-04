"""Main voice loop orchestration and mic recording sanity check."""
from __future__ import annotations

import contextlib
import threading
import time
import traceback
import wave
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from pudgy.audio import (
    AudioSource,
    EnergySpeechDetector,
    MicBuffer,
    SegmentDetector,
    SileroVadDetector,
    SpeechDetectorProto,
    amplitude_to_dbfs,
    discover_bundled_silero_vad,
    pcm_level,
    reset_speech_detector,
    save_sample,
    scan_levels,
)
from pudgy.backends import AudioBackend, CaptureProcess, terminate_process
from pudgy.capture import capture_command, open_followup_window
from pudgy.config import ChimeDirection, Phase, Settings
from pudgy.jev import FollowupDeciderProto, JevFollowupClient
from pudgy.logging import VoiceLogger
from pudgy.safety import is_affirmative, is_barge_in_stop, is_destructive_command
from pudgy.state import LoopState, StatePublisher
from pudgy.text import fmt_timing, needs_followup, speakable
from pudgy.transcribe import Transcriber
from pudgy.turn import SmartTurnDetector, TurnDetectorProto, resolve_turn_model
from pudgy.wake import (
    OnnxWakeSpotter,
    WakeSpotterProto,
    is_wake,
    load_wake_registry,
    resolve_wake_onnx_models,
    strip_wake,
    wake_words_for_names,
)


class ChimeServiceProto(Protocol):
    """Chime rendering and playback interface."""

    def ensure(self, direction: ChimeDirection = "up") -> object: ...

    def play(self, direction: ChimeDirection = "up") -> int: ...

    def regenerate_and_play_all(self) -> int: ...


class SpeakerProto(Protocol):
    """TTS playback interface supporting optional interruption."""

    def speak(
        self,
        text: str,
        timing: dict[str, float] | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool: ...


@runtime_checkable
class _LifecycleSpeakerProto(Protocol):
    """Optional warm-start / teardown hooks on a Speaker implementation."""

    def warm(self) -> bool: ...

    def close(self) -> None: ...


class AgentProto(Protocol):
    """Agent query interface."""

    def ask_with_ack(self, text: str, timing: dict[str, float] | None = None) -> str: ...


class NotifierProto(Protocol):
    """Heard-but-not-woken notifier interface."""

    def notify(self, text: str, speech_seconds: float) -> bool: ...


class _BargeInPredicate:
    """Playback-interruption predicate checking stop_event and optional voice barge-in."""

    def __init__(
        self,
        *,
        enabled: bool,
        mic: AudioSource,
        transcriber: Transcriber,
        settings: Settings,
        logger: VoiceLogger,
        clock: Callable[[], float],
        stop_event: threading.Event | None,
    ) -> None:
        self._enabled = enabled
        self._mic = mic
        self._transcriber = transcriber
        self._settings = settings
        self._logger = logger
        self._clock = clock
        self._stop_event = stop_event
        self._cursor = mic.mark() if enabled else 0
        self._voiced_audio = bytearray()
        self._threshold = max(settings.silence_rms * 3.0, 0.04)
        self._min_bytes = int(settings.bytes_per_second * 0.35)
        self._last_check: float | None = None
        self.triggered: bool = False
        self.heard: str = ""

    def __call__(self) -> bool:
        if self._stop_event is not None and self._stop_event.is_set():
            return True
        if not self._enabled:
            return False
        pairs = self._mic.next_chunks(self._cursor)
        for off, data in pairs:
            self._cursor = off + len(data)
            if pcm_level(data, mode=self._settings.level_mode) > self._threshold:
                self._voiced_audio.extend(data)
            else:
                self._voiced_audio.clear()
        if len(self._voiced_audio) < self._min_bytes:
            return False
        now = self._clock()
        if self._last_check is not None and now - self._last_check < 0.25:
            return False
        self._last_check = now
        heard = self._transcriber.transcribe(bytes(self._voiced_audio), fast=True)
        self._voiced_audio.clear()
        if is_barge_in_stop(heard):
            self.triggered = True
            self.heard = heard
            self._logger.log(f"barge-in: {heard!r}")
            return True
        return False


class VoiceLoop:
    """Coordinates mic buffering, wake detection, command capture, agent calls, and TTS."""

    def __init__(
        self,
        *,
        settings: Settings,
        backend: AudioBackend,
        state: LoopState,
        logger: VoiceLogger,
        chimes: ChimeServiceProto,
        transcriber: Transcriber,
        speaker: SpeakerProto,
        agent: AgentProto,
        notifier: NotifierProto,
        speech_detector: SpeechDetectorProto | None = None,
        wake_spotter: WakeSpotterProto | None = None,
        turn_detector: TurnDetectorProto | None = None,
        followup_decider: FollowupDeciderProto | None = None,
        clock: Callable[[], float] = time.time,
        perf_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings
        self.backend = backend
        self.state = state
        self.logger = logger
        self.chimes = chimes
        self.transcriber = transcriber
        self.speaker = speaker
        self.agent = agent
        self.notifier = notifier
        self._speech_detector = speech_detector
        self._wake_spotter = wake_spotter
        self._turn_detector = turn_detector
        self._followup_decider = followup_decider or JevFollowupClient(settings, logger)
        self._clock = clock
        self._perf_clock = perf_clock
        self._mic_lock = threading.Lock()
        self._mic_proc: CaptureProcess | None = None

    def open_mic(self) -> CaptureProcess:
        """Start the platform capture process and track it for clean UI shutdown."""
        proc = self.backend.capture_proc()
        with self._mic_lock:
            self._mic_proc = proc
        return proc

    def terminate_mic(self) -> None:
        """Terminate the active capture process if it is still running."""
        with self._mic_lock:
            proc = self._mic_proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                terminate_process(proc, timeout=0.5)

    def _make_barge_in_predicate(
        self,
        mic: AudioSource,
        stop_event: threading.Event | None,
    ) -> _BargeInPredicate:
        """Build a playback-interruption predicate checking stop_event and optional barge-in."""
        return _BargeInPredicate(
            enabled=self.settings.barge_in,
            mic=mic,
            transcriber=self.transcriber,
            settings=self.settings,
            logger=self.logger,
            clock=self._clock,
            stop_event=stop_event,
        )

    def _confirm_destructive_turn(
        self,
        mic: AudioSource,
        turn: str,
        stop_event: threading.Event | None,
        *,
        speech_detector: SpeechDetectorProto | None = None,
        turn_detector: TurnDetectorProto | None = None,
    ) -> bool:
        """Require explicit spoken confirmation before sending destructive commands."""
        if not self.settings.confirm_destructive or not is_destructive_command(turn):
            return True

        def stop_pred() -> bool:
            return bool(stop_event is not None and stop_event.is_set())

        if stop_pred():
            return False
        self.logger.log(f"safety: confirmation required for {turn!r}")
        self.speaker.speak(
            f"I heard: {speakable(turn)}. Say yes to confirm.",
            should_stop=stop_pred,
        )
        if stop_pred():
            return False
        cap = open_followup_window(
            mic,
            settings=self.settings,
            chime=self.chimes,
            transcriber=self.transcriber,
            state=self.state,
            logger=self.logger,
            speech_detector=speech_detector,
            turn_detector=turn_detector,
            stop_event=stop_event,
            clock=self._clock,
            perf_clock=self._perf_clock,
        )
        if stop_pred():
            return False
        if is_affirmative(cap.text):
            self.logger.log("safety: confirmed")
            return True
        self.logger.log(f"safety: cancelled ({cap.text!r})")
        self.state.set_phase(Phase.CANCELLED)
        self.speaker.speak("Cancelled.", should_stop=stop_pred)
        return False

    def _run_conversation(
        self,
        mic: AudioSource,
        *,
        initial_command: str,
        initial_timing: dict[str, float],
        speech_detector: SpeechDetectorProto | None = None,
        turn_detector: TurnDetectorProto | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Run the initial agent/TTS turn plus any chained follow-up rounds."""
        turn = initial_command
        round_no = 0
        timing = dict(initial_timing)
        while turn:
            if stop_event is not None and stop_event.is_set():
                break
            if not self._confirm_destructive_turn(
                mic,
                turn,
                stop_event,
                speech_detector=speech_detector,
                turn_detector=turn_detector,
            ):
                break
            round_no += 1
            tag = "" if round_no == 1 else f" [{round_no}]"
            reply = self.agent.ask_with_ack(turn, timing)
            self.logger.log(f"reply{tag}: {reply[:160]!r}")
            self.state.set_reply(reply, timing)
            spoken = speakable(reply) if reply else ""
            jev_box: list[tuple[bool, float | None]] = []
            jev_thread: threading.Thread | None = None
            if reply and self._followup_decider.enabled:

                def _eval_followup(
                    out: list[tuple[bool, float | None]],
                    rep: str,
                    usr: str,
                ) -> None:
                    out.append(self._followup_decider.decide_followup(rep, user_command=usr))

                jev_thread = threading.Thread(
                    target=_eval_followup,
                    args=(jev_box, reply, turn),
                    daemon=True,
                    name="pudgy-jev-followup",
                )
                jev_thread.start()

            interrupted = False
            barge_in_heard = ""
            if spoken:
                stop_pred = self._make_barge_in_predicate(mic, stop_event)
                interrupted = self.speaker.speak(spoken, timing, should_stop=stop_pred)
                if stop_pred.triggered:
                    barge_in_heard = stop_pred.heard
            self.logger.log(fmt_timing(timing, tag))
            self.state.set_timings(timing)
            if interrupted:
                if stop_event is not None and stop_event.is_set():
                    break
                barge_cmd = (
                    strip_wake(barge_in_heard)
                    if is_wake(barge_in_heard, allow_bare=True)
                    else ""
                )
                if barge_cmd:
                    self.logger.log(f"barge-in command{tag}: {barge_cmd!r}")
                    turn = barge_cmd
                    timing = {}
                    continue
                self.logger.log(f"followup skipped{tag}: interrupted")
                break
            jev_prob: float | None = None
            if jev_thread is not None:
                jev_thread.join(timeout=self.settings.jev_timeout + 0.5)
                if jev_box:
                    listen, jev_prob = jev_box[0]
                else:
                    listen = needs_followup(reply)
            else:
                listen = needs_followup(reply)
            jev_note = f" (jev={jev_prob:.2f})" if jev_prob is not None else ""
            self.logger.log(f"followup needed{tag}: {listen}{jev_note}")
            if not listen or (stop_event is not None and stop_event.is_set()):
                break

            cap = open_followup_window(
                mic,
                settings=self.settings,
                chime=self.chimes,
                transcriber=self.transcriber,
                state=self.state,
                logger=self.logger,
                timing=timing,
                speech_detector=speech_detector,
                turn_detector=turn_detector,
                play_ack_on_decode=self.settings.ack_overlap_stt,
                stop_event=stop_event,
                clock=self._clock,
                perf_clock=self._perf_clock,
            )
            turn = cap.text
            cue = timing.get("fup_chime")
            timing = {"cmd": cap.waited, "cmd_dec": cap.decode}
            if cap.ack_seconds is not None:
                timing["ack"] = cap.ack_seconds
                if cap.ack_overlap is not None:
                    timing["overlap"] = cap.ack_overlap
            if cue is not None:
                timing["fup_chime"] = cue
            if not turn:
                if stop_event is not None and stop_event.is_set():
                    break
                self.logger.log(
                    f"followup{tag}: nothing within {self.settings.followup_window:.0f}s"
                )
                self.state.set_phase(Phase.CANCELLED)
                self.chimes.play("down")
                break
            self.logger.log(f"followup{tag}: {turn!r}")

    def _run_turn(
        self,
        mic: AudioSource,
        *,
        text: str,
        segment: bytes,
        seg_end: int,
        close_s: float,
        wake_dec: float,
        speech_detector: SpeechDetectorProto | None = None,
        turn_detector: TurnDetectorProto | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Handle one confirmed wake turn and delegate follow-ups to `_run_conversation`."""
        save_sample(
            segment,
            "accept",
            state_dir=self.settings.state_dir,
            rate=self.settings.rate,
            logger=self.logger,
        )
        self.state.count_wake()
        self.state.set_transcript(text)
        self.state.set_phase(Phase.WAKE)
        self.logger.log(f"WAKE: {text!r}")

        command = strip_wake(text)
        if len(command.split()) >= 2:
            # Same-breath command: skip the "speak now" chime and re-decode with accurate model.
            t_dec = self._perf_clock()
            accurate = self.transcriber.transcribe(segment, fast=False)
            cmd_dec = self._perf_clock() - t_dec
            refined = strip_wake(accurate)
            if refined:
                command = refined
            self.logger.log(f"command (same breath): {command!r} (dec={cmd_dec:.2f}s)")
            base_timing = {
                "close": close_s,
                "wake": wake_dec,
                "cmd": 0.0,
                "cmd_dec": cmd_dec,
            }
        else:
            chime_from = mic.mark()
            t_ch = self._perf_clock()
            rc = self.chimes.play("up")
            chime_s = self._perf_clock() - t_ch
            chime_to = mic.mark()
            self.logger.log(f"chime played (up, rc={rc}, {int(chime_s * 1000)}ms)")

            pre = mic.blob(seg_end, chime_from)
            cap = capture_command(
                mic,
                chime_to,
                settings=self.settings,
                transcriber=self.transcriber,
                state=self.state,
                logger=self.logger,
                preseed=pre,
                speech_detector=speech_detector,
                turn_detector=turn_detector,
                ack_chime=self.chimes if self.settings.ack_overlap_stt else None,
                stop_event=stop_event,
                clock=self._clock,
                perf_clock=self._perf_clock,
            )
            command = cap.text
            base_timing = {
                "close": close_s,
                "wake": wake_dec,
                "chime": chime_s,
                "cmd": cap.waited,
                "cmd_dec": cap.decode,
            }
            if cap.ack_seconds is not None:
                base_timing["ack"] = cap.ack_seconds
                if cap.ack_overlap is not None:
                    base_timing["overlap"] = cap.ack_overlap
            if not command:
                if stop_event is not None and stop_event.is_set():
                    self.state.set_phase(Phase.IDLE)
                    return
                self.logger.log("command: empty, request cancelled")
                self.logger.log(fmt_timing(base_timing, " (cancelled)"))
                self.state.set_phase(Phase.CANCELLED)
                self.logger.log(f"cancel chime played (down, rc={self.chimes.play('down')})")
                self.state.set_phase(Phase.IDLE)
                return

        self._run_conversation(
            mic,
            initial_command=command,
            initial_timing=base_timing,
            speech_detector=speech_detector,
            turn_detector=turn_detector,
            stop_event=stop_event,
        )
        self.state.set_phase(Phase.IDLE)

    def _run_instant_wake_turn(
        self,
        mic: AudioSource,
        *,
        wake_name: str,
        score: float,
        segment: bytes,
        speech_detector: SpeechDetectorProto | None = None,
        turn_detector: TurnDetectorProto | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Handle an instant ONNX wake hit: chime immediately and capture the command."""
        save_sample(
            segment,
            "accept",
            state_dir=self.settings.state_dir,
            rate=self.settings.rate,
            logger=self.logger,
        )
        self.state.count_wake()
        self.state.set_wake_score(score)
        self.state.set_transcript(wake_name)
        self.state.set_phase(Phase.WAKE)
        self.logger.log(f"WAKE (onnx): {wake_name!r} score={score:.2f}")

        t_ch = self._perf_clock()
        rc = self.chimes.play("up")
        chime_s = self._perf_clock() - t_ch
        chime_to = mic.mark()
        self.logger.log(f"chime played (up, rc={rc}, {int(chime_s * 1000)}ms)")

        cap = capture_command(
            mic,
            chime_to,
            settings=self.settings,
            transcriber=self.transcriber,
            state=self.state,
            logger=self.logger,
            speech_detector=speech_detector,
            turn_detector=turn_detector,
            ack_chime=self.chimes if self.settings.ack_overlap_stt else None,
            stop_event=stop_event,
            clock=self._clock,
            perf_clock=self._perf_clock,
        )
        base_timing = {
            "chime": chime_s,
            "cmd": cap.waited,
            "cmd_dec": cap.decode,
        }
        if cap.ack_seconds is not None:
            base_timing["ack"] = cap.ack_seconds
            if cap.ack_overlap is not None:
                base_timing["overlap"] = cap.ack_overlap
        if not cap.text:
            if stop_event is not None and stop_event.is_set():
                self.state.set_phase(Phase.IDLE)
                return
            self.logger.log("command: empty, request cancelled")
            self.logger.log(fmt_timing(base_timing, " (cancelled)"))
            self.state.set_phase(Phase.CANCELLED)
            self.logger.log(f"cancel chime played (down, rc={self.chimes.play('down')})")
            self.state.set_phase(Phase.IDLE)
            return

        self._run_conversation(
            mic,
            initial_command=cap.text,
            initial_timing=base_timing,
            speech_detector=speech_detector,
            turn_detector=turn_detector,
            stop_event=stop_event,
        )
        self.state.set_phase(Phase.IDLE)

    def _build_turn_detector(self) -> TurnDetectorProto | None:
        if self._turn_detector is not None:
            return self._turn_detector if self._turn_detector.ready else None
        if not self.settings.turn_enabled:
            return None
        model_path = resolve_turn_model(
            self.settings.turn_model_path,
            self.settings.turn_dir,
            self.settings.models_turn_dir,
        )
        if model_path is None:
            return None
        detector = SmartTurnDetector(
            model_path,
            rate=self.settings.rate,
            logger=self.logger,
        )
        return detector if detector.ready else None

    def _build_speech_detector(self) -> SpeechDetectorProto:
        if self._speech_detector is not None:
            return self._speech_detector
        if not self.settings.vad_enabled:
            return EnergySpeechDetector(self.settings.silence_rms)
        model_path = self.settings.vad_model_path or discover_bundled_silero_vad()
        if model_path is None:
            self.logger.log("vad: Silero model not found, using loudness gate")
            return EnergySpeechDetector(self.settings.silence_rms)
        return SileroVadDetector(
            model_path,
            threshold=self.settings.vad_threshold,
            rate=self.settings.rate,
            fallback_rms=self.settings.silence_rms,
            logger=self.logger,
        )

    def _build_wake_spotter(self) -> WakeSpotterProto | None:
        if self._wake_spotter is not None:
            return self._wake_spotter if self._wake_spotter.ready else None
        paths = resolve_wake_onnx_models(
            self.settings.wake_onnx_path,
            self.settings.wake_dir,
            self.settings.models_wake_dir,
            active=self.settings.wake_active,
        )
        if not paths:
            return None
        spotter = OnnxWakeSpotter(
            paths,
            features_dir=self.settings.wake_features_dir,
            threshold=self.settings.wake_threshold,
            logger=self.logger,
        )
        return spotter if spotter.ready else None

    def run(
        self,
        *,
        seconds: float | None = None,
        once: bool = False,
        stop_event: threading.Event | None = None,
    ) -> int:
        """Run the always-on wake/command/reply loop until stopped or mic failure."""
        self.state.set_backend(self.backend.describe(), self.backend.device_name)
        self.state.set_phase(Phase.IDLE)
        publisher = StatePublisher(
            self.state,
            self.settings.state_json_path,
            meta={
                "silence_rms": self.settings.silence_rms,
                "wake_model_name": self.settings.wake_model_name,
                "wake_threshold": self.settings.wake_threshold,
                "vad_enabled": self.settings.vad_enabled,
                "vad_threshold": self.settings.vad_threshold,
            },
        ).start()
        if self.settings.audio_keepalive:
            try:
                if self.backend.open_playback(dither_lsb=self.settings.keepalive_dither):
                    self.logger.log(
                        "audio: playback keepalive active "
                        f"(dither={self.settings.keepalive_dither})"
                    )
            except Exception as exc:
                self.logger.log(f"audio: playback keepalive disabled ({exc})")

        try:
            return self._run_inner(seconds=seconds, once=once, stop_event=stop_event)
        finally:
            self.state.set_stopping(True)
            self.state.set_phase(Phase.STOPPING)
            if isinstance(self.speaker, _LifecycleSpeakerProto):
                with contextlib.suppress(Exception):
                    self.speaker.close()
            with contextlib.suppress(Exception):
                publisher.stop()
            with contextlib.suppress(Exception):
                self.backend.close_playback()

    def _run_inner(
        self,
        *,
        seconds: float | None = None,
        once: bool = False,
        stop_event: threading.Event | None = None,
    ) -> int:
        for direction in ("up", "down", "ack"):
            self.chimes.ensure(direction)
        if isinstance(self.speaker, _LifecycleSpeakerProto):
            t_tts = self._perf_clock()
            if self.speaker.warm():
                self.logger.log(
                    f"tts: warm piper worker ready in {self._perf_clock() - t_tts:.2f}s"
                )

        speech_detector = self._build_speech_detector()
        wake_spotter = self._build_wake_spotter()
        turn_detector = self._build_turn_detector()
        reg_dirs = [self.settings.wake_dir, self.settings.models_wake_dir]
        if self.settings.wake_onnx_path is not None:
            extra_dir = (
                self.settings.wake_onnx_path
                if self.settings.wake_onnx_path.is_dir()
                else self.settings.wake_onnx_path.parent
            )
            reg_dirs.insert(0, extra_dir)
        registry = load_wake_registry(*reg_dirs)
        if wake_spotter is not None:
            names = ", ".join(wake_spotter.model_names)
            words = wake_words_for_names(wake_spotter.model_names, registry)
            self.state.set_wake_detector(f"onnx:{names}")
            self.state.set_wake_words(words)
            words_note = f" words=[{', '.join(words)}]" if words else ""
            self.logger.log(
                f"wake: instant ONNX active ({names}, "
                f"threshold={self.settings.wake_threshold:.2f}){words_note}"
            )
        else:
            self.state.set_wake_detector(f"whisper:{self.settings.wake_model_name}")
            self.state.set_wake_words(("hey pudgy", "okay pudgy", "hi pudgy"))
            requested = self.settings.wake_active or ", ".join(registry.active)
            if requested:
                self.logger.log(
                    f"wake: configured ONNX model '{requested}' unavailable; "
                    f"using Whisper ({self.settings.wake_model_name})"
                )

        t_warm = self._perf_clock()
        self.transcriber.warm()
        self.logger.log(
            f"whisper: warmed {self.settings.wake_model_name} + "
            f"{self.settings.cmd_model_name} in {self._perf_clock() - t_warm:.2f}s"
        )

        if isinstance(speech_detector, SileroVadDetector):
            self.logger.log(
                f"vad: Silero VAD enabled (threshold={self.settings.vad_threshold:.2f}, "
                f"silence_rms={self.settings.silence_rms})"
            )
        if isinstance(turn_detector, SmartTurnDetector):
            self.logger.log(
                f"turn: Smart Turn v3 enabled ({turn_detector.model_path.name}, "
                f"threshold={self.settings.turn_threshold:.2f})"
            )
        if self._followup_decider.enabled:
            self.logger.log(
                f"followup: Jev active ({self._followup_decider.provider}, "
                f"model={self._followup_decider.model}, "
                f"threshold={self.settings.jev_threshold:.2f})"
            )

        proc = self.open_mic()
        mic = MicBuffer(
            proc,
            rate=self.settings.rate,
            chunk_bytes=self.settings.chunk_bytes,
            keep_seconds=self.settings.buffer_seconds,
            level_mode=self.settings.level_mode,
            on_level=self.state.observe_level,
            logger=self.logger,
        ).start()
        self.logger.log(f"run: started (agent={self.settings.agent_key})")

        detector = SegmentDetector(
            rate=self.settings.rate,
            silence_rms=self.settings.silence_rms,
            preroll_seconds=self.settings.preroll_seconds,
            seg_end_silence=self.settings.seg_end_silence,
            seg_max_seconds=self.settings.seg_max_seconds,
            min_voice_chunks=self.settings.min_voice_chunks,
            speech_detector=speech_detector,
        )
        last_wake: float | None = None
        idle_peak = 0.0
        completed_turn = False
        t0 = self._clock()
        cursor = mic.mark()
        accept_tail_bytes = int(self.settings.bytes_per_second * 1.5)

        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    self.logger.log("run: stop requested")
                    break
                if seconds is not None and self._clock() - t0 > seconds:
                    break
                pairs = mic.next_chunks(cursor)
                if not pairs:
                    if mic.dead:
                        self.logger.log("run: mic lost, exiting so the unit restarts")
                        self.state.set_error("mic lost")
                        return 1
                    mic.wait(cursor, 0.05)
                    continue

                for off, data in pairs:
                    cursor = off + len(data)
                    lvl = pcm_level(data, mode=self.settings.level_mode)
                    idle_peak = max(idle_peak, lvl)

                    if wake_spotter is not None:
                        hit = wake_spotter.detect(data)
                        if hit is None:
                            continue
                        now = self._clock()
                        if (
                            last_wake is not None
                            and now - last_wake < self.settings.wake_cooldown
                        ):
                            wake_spotter.reset()
                            continue
                        wake_name, score = hit
                        segment = mic.blob(max(0, cursor - accept_tail_bytes), cursor)
                        try:
                            last_wake = now
                            self._run_instant_wake_turn(
                                mic,
                                wake_name=wake_name,
                                score=score,
                                segment=segment,
                                speech_detector=speech_detector,
                                turn_detector=turn_detector,
                                stop_event=stop_event,
                            )
                        except Exception:  # fault isolation: one bad turn never kills the loop
                            self.logger.log(f"turn failed: {traceback.format_exc(limit=3)}")
                            self.state.set_error("turn failed")
                            self.state.set_phase(Phase.IDLE)
                        finally:
                            completed_turn = True
                            cursor = mic.mark()
                            wake_spotter.reset()
                            reset_speech_detector(speech_detector)
                        break

                    seg = detector.feed(off, data, lvl, self._clock())
                    if seg is None:
                        continue

                    segment = mic.blob(seg.start, seg.end)
                    seg_speech, _ = scan_levels(
                        segment,
                        chunk_bytes=self.settings.chunk_bytes,
                        rate=self.settings.rate,
                        silence_rms=self.settings.silence_rms,
                        mode=self.settings.level_mode,
                        speech_detector=speech_detector,
                    )
                    t_dec = self._perf_clock()
                    text = self.transcriber.transcribe(segment, fast=True)
                    wake_dec = self._perf_clock() - t_dec
                    if not text:
                        continue
                    now = self._clock()
                    if (
                        last_wake is not None
                        and now - last_wake < self.settings.wake_cooldown
                    ):
                        continue
                    if not is_wake(text, allow_bare=True):
                        self.logger.log(f"heard (no wake): {text!r}")
                        self.notifier.notify(text, seg_speech)
                        continue

                    try:
                        last_wake = now
                        self._run_turn(
                            mic,
                            text=text,
                            segment=segment,
                            seg_end=seg.end,
                            close_s=seg.close_seconds,
                            wake_dec=wake_dec,
                            speech_detector=speech_detector,
                            turn_detector=turn_detector,
                            stop_event=stop_event,
                        )
                    except Exception:  # fault isolation: one bad turn never kills the loop
                        self.logger.log(f"turn failed: {traceback.format_exc(limit=3)}")
                        self.state.set_error("turn failed")
                        self.state.set_phase(Phase.IDLE)
                    finally:
                        completed_turn = True
                        cursor = mic.mark()
                        detector.reset()
                    # Stop consuming pre-turn `pairs` so the next poll starts at post-turn `cursor`.
                    break

                if once and completed_turn:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            mic.stop()
            proc.terminate()
            with self._mic_lock:
                self._mic_proc = None
            self.state.set_stopping(True)
            self.state.set_phase(Phase.STOPPING)
            peak_db = amplitude_to_dbfs(idle_peak, floor_db=-90.0)
            self.logger.log(f"run: stopped (idle peak {peak_db:.1f} dBFS)")
        return 0

    def record(self, seconds: float = 4.0) -> int:
        """Mic sanity check: capture `seconds` of audio and log peak level + transcript."""
        self.settings.state_dir.mkdir(parents=True, exist_ok=True)
        wav_path = self.settings.state_dir / "cmd.wav"
        want = int(self.settings.bytes_per_second * seconds)
        proc = self.open_mic()
        buf = bytearray()
        try:
            stdout = proc.stdout
            if stdout is not None:
                while len(buf) < want:
                    data = stdout.read(min(self.settings.chunk_bytes, want - len(buf)))
                    if not data:
                        break
                    buf += data
        finally:
            proc.terminate()
            with self._mic_lock:
                self._mic_proc = None
        frames = bytes(buf)
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.settings.rate)
            w.writeframes(frames)
        text = self.transcriber.transcribe(frames)
        db = amplitude_to_dbfs(
            pcm_level(frames, mode=self.settings.level_mode),
            floor_db=-90.0,
        )
        self.logger.log(f"record: peak {db:.1f} dBFS | text={text!r}")
        return 0
