"""Main voice loop orchestration and mic recording sanity check."""
from __future__ import annotations

import contextlib
import threading
import time
import traceback
import wave
from collections.abc import Callable

from pudgy.agent import AgentClient
from pudgy.audio import (
    AudioSource,
    MicBuffer,
    SegmentDetector,
    amplitude_to_dbfs,
    pcm_peak_level,
    save_sample,
    scan_levels,
)
from pudgy.backends import AudioBackend, CaptureProcess
from pudgy.capture import capture_command, open_followup_window
from pudgy.chime import ChimeManager
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.notify import UnwokenNotifier
from pudgy.state import LoopState
from pudgy.text import fmt_timing, needs_followup, speakable
from pudgy.transcribe import Transcriber
from pudgy.tts import Speaker
from pudgy.wake import is_wake, strip_wake


class VoiceLoop:
    """Coordinates mic buffering, wake detection, command capture, agent calls, and TTS."""

    def __init__(
        self,
        *,
        settings: Settings,
        backend: AudioBackend,
        state: LoopState,
        logger: VoiceLogger,
        chimes: ChimeManager,
        transcriber: Transcriber,
        speaker: Speaker,
        agent: AgentClient,
        notifier: UnwokenNotifier,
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
                proc.terminate()

    def _run_conversation(
        self,
        mic: AudioSource,
        *,
        initial_command: str,
        initial_timing: dict[str, float],
        stop_event: threading.Event | None = None,
    ) -> None:
        """Run the initial agent/TTS turn plus any chained follow-up rounds."""
        turn = initial_command
        round_no = 0
        timing = dict(initial_timing)
        while turn:
            if stop_event is not None and stop_event.is_set():
                break
            round_no += 1
            tag = "" if round_no == 1 else f" [{round_no}]"
            reply = self.agent.ask_with_ack(turn, timing)
            self.logger.log(f"reply{tag}: {reply[:160]!r}")
            self.state.set_reply(reply, timing)
            spoken = speakable(reply) if reply else ""
            if spoken:
                self.speaker.speak(spoken, timing)
            self.logger.log(fmt_timing(timing, tag))
            self.state.set_timings(timing)
            listen = needs_followup(reply)
            self.logger.log(f"followup needed{tag}: {listen}")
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
                stop_event=stop_event,
                clock=self._clock,
                perf_clock=self._perf_clock,
            )
            turn = cap.text
            cue = timing.get("fup_chime")
            timing = {"cmd": cap.waited, "cmd_dec": cap.decode}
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
            if len(refined.split()) >= 2:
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
            stop_event=stop_event,
        )
        self.state.set_phase(Phase.IDLE)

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
        for direction in ("up", "down", "ack"):
            self.chimes.ensure(direction)

        t_warm = self._perf_clock()
        self.transcriber.warm()
        self.logger.log(
            f"whisper: warmed {self.settings.wake_model_name} + "
            f"{self.settings.cmd_model_name} in {self._perf_clock() - t_warm:.2f}s"
        )

        proc = self.open_mic()
        mic = MicBuffer(
            proc,
            rate=self.settings.rate,
            chunk_bytes=self.settings.chunk_bytes,
            keep_seconds=self.settings.buffer_seconds,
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
        )
        last_wake: float | None = None
        idle_peak = 0.0
        completed_turn = False
        t0 = self._clock()
        cursor = mic.mark()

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
                    lvl = pcm_peak_level(data)
                    idle_peak = max(idle_peak, lvl)
                    seg = detector.feed(off, data, lvl, self._clock())
                    if seg is None:
                        continue

                    segment = mic.blob(seg.start, seg.end)
                    seg_speech, _ = scan_levels(
                        segment,
                        chunk_bytes=self.settings.chunk_bytes,
                        rate=self.settings.rate,
                        silence_rms=self.settings.silence_rms,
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
        db = amplitude_to_dbfs(pcm_peak_level(frames), floor_db=-90.0)
        self.logger.log(f"record: peak {db:.1f} dBFS | text={text!r}")
        return 0
