"""Command capture state machine with endpoint completeness guard and follow-up cue."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pudgy.audio import (
    AudioSource,
    SpeechDetectorProto,
    amplitude_to_dbfs,
    pcm_level,
    reset_speech_detector,
    scan_levels,
)
from pudgy.chime import ChimePlayerProto
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from pudgy.text import is_filler_only, needs_more_speech
from pudgy.transcribe import Transcriber
from pudgy.turn import TurnDetectorProto


@dataclass(frozen=True)
class Capture:
    """One command capture: the transcript plus timings for the log."""

    text: str
    speech: float  # seconds of audio above the level gate
    decode: float  # whisper seconds spent inside this capture
    waited: float  # wall seconds from `start` to giving up
    extended: bool  # the endpoint guard held the gate open for a re-decode
    turn_prob: float | None = None
    ack_seconds: float | None = None
    ack_overlap: float | None = None


def followup_cue(
    mic: AudioSource,
    chime: ChimePlayerProto,
    logger: VoiceLogger,
    *,
    fail_rc: int = -1,
    timing: dict[str, float] | None = None,
    perf_clock: Callable[[], float] = time.perf_counter,
) -> int:
    """Play the ascending 'still listening' cue and return the post-cue capture cursor."""
    t_ch = perf_clock()
    try:
        rc = chime.play("up")
    except Exception as exc:  # cue failure must never cost the follow-up turn
        rc = fail_rc
        logger.log(f"followup chime failed ({exc}), opening window anyway")
    cue_s = perf_clock() - t_ch
    cursor = mic.mark()
    logger.log(f"followup chime played (up, rc={rc}, {int(cue_s * 1000)}ms)")
    if timing is not None:
        timing["fup_chime"] = cue_s
    return cursor


def _empty_timeout_reached(
    *,
    elapsed: float,
    speech: float,
    followup: bool,
    settings: Settings,
    logger: VoiceLogger,
) -> bool:
    """True when no speech arrived within the initial silence ceiling."""
    if speech > 0:
        return False
    if not followup and elapsed > settings.cmd_empty_max:
        logger.log(f"command: empty, nothing said within {settings.cmd_empty_max:.1f}s")
        return True
    return followup and elapsed > settings.followup_window


def capture_command(
    mic: AudioSource,
    start: int,
    *,
    settings: Settings,
    transcriber: Transcriber,
    state: LoopState,
    logger: VoiceLogger,
    preseed: bytes = b"",
    followup: bool = False,
    speech_detector: SpeechDetectorProto | None = None,
    turn_detector: TurnDetectorProto | None = None,
    ack_chime: ChimePlayerProto | None = None,
    stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.time,
    perf_clock: Callable[[], float] = time.perf_counter,
) -> Capture:
    """Collect audio from absolute offset `start` until speech ends, then transcribe."""
    audio = bytearray(preseed)
    state.set_phase(Phase.FOLLOWUP if followup else Phase.CAPTURE)
    reset_speech_detector(speech_detector)
    speech, _ = scan_levels(
        preseed,
        chunk_bytes=settings.chunk_bytes,
        rate=settings.rate,
        silence_rms=settings.silence_rms,
        mode=settings.level_mode,
        speech_detector=speech_detector,
    )
    # Reset trailing silence so a slow wake decode never instantly closes post-chime capture.
    silence = 0.0
    peak = pcm_level(preseed, mode=settings.level_mode) if preseed else 0.0
    cursor = start
    started = clock()
    deadline = started + settings.cmd_max
    gate = settings.cmd_end_silence
    decode_total = 0.0
    pause_extended = False
    ever_extended = False
    turn_checked = False
    turn_prob: float | None = None
    ack_played = False
    ack_seconds: float | None = None
    ack_overlap: float | None = None
    decoded = False
    stopped = False
    text = ""
    bps = settings.bytes_per_second

    while True:
        if stop_event is not None and stop_event.is_set():
            stopped = True
            break
        pairs = mic.next_chunks(cursor)
        if not pairs:
            if mic.dead:
                break
            now = clock()
            if now > deadline or _empty_timeout_reached(
                elapsed=now - started,
                speech=speech,
                followup=followup,
                settings=settings,
                logger=logger,
            ):
                break
            mic.wait(cursor, 0.05)
            continue

        for off, data in pairs:
            cursor = off + len(data)
            audio += data
            lvl = pcm_level(data, mode=settings.level_mode)
            peak = max(peak, lvl)
            step = len(data) / bps
            voiced = (
                speech_detector.is_speech(data, lvl)
                if speech_detector is not None
                else (lvl > settings.silence_rms)
            )
            if voiced:
                speech += step
                silence = 0.0
                pause_extended = False
                turn_checked = False
                gate = settings.cmd_end_silence
            else:
                silence += step

        if stop_event is not None and stop_event.is_set():
            stopped = True
            break
        now = clock()
        if now > deadline or _empty_timeout_reached(
            elapsed=now - started,
            speech=speech,
            followup=followup,
            settings=settings,
            logger=logger,
        ):
            break
        if speech < settings.cmd_min_speech:
            continue

        if (
            turn_detector is not None
            and turn_detector.ready
            and not turn_checked
            and not pause_extended
            and silence >= settings.turn_pause_check
            and silence < settings.cmd_end_silence_max
        ):
            prob = turn_detector.predict_end_of_turn(bytes(audio))
            turn_checked = True
            if prob is not None:
                turn_prob = prob
                if prob >= settings.turn_threshold:
                    gate = min(gate, silence)
                else:
                    pause_extended = True
                    ever_extended = True
                    gate = settings.cmd_end_silence_max
                    continue

        if silence < gate:
            continue

        ack_started = False
        ack_thread: threading.Thread | None = None
        ack_rc = -1
        ack_s = 0.0
        if ack_chime is not None and not ack_played and speech > 0:
            ack_started = True
            chime_player = ack_chime

            def _play_ack(player: ChimePlayerProto = chime_player) -> None:
                nonlocal ack_rc, ack_s
                t_a = perf_clock()
                try:
                    ack_rc = player.play("ack")
                except Exception as exc:
                    ack_rc = -1
                    logger.log(f"ack chime failed ({exc})")
                ack_s = perf_clock() - t_a

            ack_thread = threading.Thread(target=_play_ack, daemon=True, name="pudgy-stt-ack")
            ack_thread.start()

        t_dec = perf_clock()
        text = transcriber.transcribe(bytes(audio)) if speech > 0 else ""
        dec_s = perf_clock() - t_dec
        decode_total += dec_s
        decoded = True

        if ack_thread is not None:
            ack_thread.join()
            ack_played = True
            ack_seconds = ack_s
            ack_overlap = min(ack_s, dec_s)
            logger.log(
                f"ack played (rc={ack_rc}, {int(ack_s * 1000)}ms, "
                f"stt_overlap={int(ack_overlap * 1000)}ms)"
            )

        if (
            not pause_extended
            and silence < settings.cmd_end_silence_max
            and needs_more_speech(text)
        ):
            pause_extended = True
            ever_extended = True
            gate = settings.cmd_end_silence_max
            if ack_started:
                cursor = mic.mark()
            continue
        break

    if speech > 0 and not decoded and not stopped:
        t_dec = perf_clock()
        text = transcriber.transcribe(bytes(audio))
        decode_total += perf_clock() - t_dec

    if not followup and text and is_filler_only(text):
        logger.log(f"command: filler-only ({text!r}), cancelled")
        text = ""

    waited = clock() - started
    state.set_transcript(text)
    db = amplitude_to_dbfs(peak, floor_db=-90.0)
    turn_note = f" turn={turn_prob:.2f}" if turn_prob is not None else ""
    if followup:
        logger.log(
            f"followup: peak={db:.1f} dBFS speech={speech:.1f}s "
            f"dec={decode_total:.2f}s ext={int(ever_extended)}{turn_note} text={text!r}"
        )
    else:
        logger.log(
            f"command: speech={speech:.1f}s peak={db:.1f} dBFS "
            f"dec={decode_total:.2f}s ext={int(ever_extended)}{turn_note} text={text!r}"
        )
    return Capture(
        text,
        speech,
        decode_total,
        waited,
        ever_extended,
        turn_prob=turn_prob,
        ack_seconds=ack_seconds,
        ack_overlap=ack_overlap,
    )


def open_followup_window(
    mic: AudioSource,
    *,
    settings: Settings,
    chime: ChimePlayerProto,
    transcriber: Transcriber,
    state: LoopState,
    logger: VoiceLogger,
    timing: dict[str, float] | None = None,
    speech_detector: SpeechDetectorProto | None = None,
    turn_detector: TurnDetectorProto | None = None,
    play_ack_on_decode: bool = False,
    stop_event: threading.Event | None = None,
    clock: Callable[[], float] = time.time,
    perf_clock: Callable[[], float] = time.perf_counter,
) -> Capture:
    """Cue, then listen: the follow-up turn's single entry point (2026-12-03)."""
    if stop_event is not None and stop_event.is_set():
        return Capture("", 0.0, 0.0, 0.0, False)
    cursor = followup_cue(
        mic,
        chime,
        logger,
        fail_rc=settings.fup_chime_rc_fail,
        timing=timing,
        perf_clock=perf_clock,
    )
    return capture_command(
        mic,
        cursor,
        settings=settings,
        transcriber=transcriber,
        state=state,
        logger=logger,
        followup=True,
        speech_detector=speech_detector,
        turn_detector=turn_detector,
        ack_chime=chime if play_ack_on_decode else None,
        stop_event=stop_event,
        clock=clock,
        perf_clock=perf_clock,
    )
