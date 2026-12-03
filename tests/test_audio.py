"""Tests for PCM level metering, MicBuffer offset addressing, and sample saving."""
from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

from pudgy.audio import (
    MicBuffer,
    SegmentDetector,
    SpeechDetectorProto,
    amplitude_to_dbfs,
    is_pcm_wav,
    pcm_level,
    pcm_peak_level,
    pcm_rms_level,
    save_sample,
    scan_levels,
)
from pudgy.logging import VoiceLogger
from tests.conftest import FakeProc, FakeStdout, tone_bytes


def _wait_end(mic: MicBuffer, target: int, timeout: float = 3.0) -> int:
    deadline = time.time() + timeout
    while time.time() < deadline:
        end = mic.mark()
        if end >= target:
            return end
        time.sleep(0.01)
    raise AssertionError(f"buffer stalled at {mic.mark()}/{target}")


class TestLevels:
    def test_pcm_peak_level_edge_cases(self) -> None:
        assert pcm_peak_level(b"") == 0.0
        assert pcm_peak_level(b"\x01") == 0.0
        assert pcm_peak_level(b"\x00\x00" * 100) == 0.0
        assert pcm_peak_level(tone_bytes(0.1)) > 0.012

    def test_pcm_rms_level_and_mode_dispatch(self) -> None:
        tone = tone_bytes(0.1)
        rms = pcm_rms_level(tone)
        peak = pcm_peak_level(tone)
        assert 0.012 < rms < peak
        assert pcm_level(tone, mode="rms") == rms
        assert pcm_level(tone, mode="peak") == peak
        assert pcm_rms_level(b"") == 0.0

    def test_scan_levels_counts_speech_and_trailing_silence(self) -> None:
        tone = tone_bytes(0.25)[:4000]
        silence = b"\x00" * 4000
        speech_s, silence_s = scan_levels(tone + silence + silence)
        assert abs(speech_s - 0.125) < 1e-6
        assert abs(silence_s - 0.250) < 1e-6


class TestMicBuffer:
    def test_offset_addressing_and_blob(self) -> None:
        payload = tone_bytes(1.0)
        assert len(payload) % 2 == 0
        levels: list[float] = []
        mic = MicBuffer(FakeProc(FakeStdout(payload)), on_level=levels.append).start()
        try:
            assert _wait_end(mic, len(payload)) == len(payload)
            assert levels and max(levels) > 0.012

            pairs = mic.next_chunks(0)
            assert pairs[0][0] == 0
            assert b"".join(d for _, d in pairs) == payload
            for (off, data), (next_off, _) in zip(pairs, pairs[1:], strict=False):
                assert off + len(data) == next_off

            cursor = 4000 + 100
            trimmed = mic.next_chunks(cursor)
            assert trimmed[0][0] == cursor
            assert trimmed[0][1] == payload[cursor:8000]
            assert b"".join(d for _, d in trimmed) == payload[cursor:]
            assert mic.next_chunks(mic.mark() + 8000) == []

            assert mic.blob(1500, 1500 + 8000 + 777) == payload[1500 : 1500 + 8000 + 777]
            assert mic.blob(8003) == payload[8003:]
            assert mic.blob(0, 10) == payload[:10]
            assert mic.blob(mic.mark() + 100) == b""
            assert mic.blob(0, 0) == b""
        finally:
            mic.stop()

    def test_short_reads_coalesce_to_chunk_size(self) -> None:
        payload = tone_bytes(0.5)
        mic = MicBuffer(FakeProc(FakeStdout(payload, chunk=340))).start()
        try:
            _wait_end(mic, len(payload))
            chunks = list(mic.chunks)
            assert len(chunks) == 4
            assert all(len(d) == 4000 for _, d in chunks)
            assert mic.blob(0) == payload
        finally:
            mic.stop()

    def test_old_chunks_are_evicted(self) -> None:
        payload = tone_bytes(0.6)
        mic = MicBuffer(FakeProc(FakeStdout(payload)), keep_seconds=0.001).start()
        try:
            _wait_end(mic, len(payload))
            held = b"".join(d for _, d in list(mic.chunks))
            assert len(held) < len(payload)
            assert len(held) <= 4000
            assert payload.endswith(held)
        finally:
            mic.stop()

    def test_marks_dead_on_eof_and_missing_stdout(self, logger: VoiceLogger) -> None:
        mic = MicBuffer(FakeProc(None), logger=logger).start()
        deadline = time.time() + 2.0
        while not mic.dead and time.time() < deadline:
            time.sleep(0.01)
        assert mic.dead
        assert any("no stdout" in msg for _, msg in logger.recent_entries())


def test_save_sample_writes_wav_and_prunes_old(tmp_path: Path, logger: VoiceLogger) -> None:
    state_dir = tmp_path / "state"
    accepts = state_dir / "accepts"
    accepts.mkdir(parents=True)
    for i in range(22):
        (accepts / f"20260101-0000{i:02d}.wav").write_bytes(b"old")

    saved = save_sample(
        tone_bytes(0.1),
        "accept",
        state_dir=state_dir,
        keep_last=20,
        logger=logger,
    )
    assert saved is not None and saved.exists()
    with wave.open(str(saved), "rb") as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
    assert len(list(accepts.iterdir())) == 20  # keeps exact keep_last count

    assert save_sample(tone_bytes(0.1), "accept", state_dir=state_dir, keep_last=0) is None
    assert list(accepts.iterdir()) == []


class TestHelpersAndSegmentDetector:
    def test_amplitude_to_dbfs_and_is_pcm_wav(self, tmp_path: Path) -> None:
        assert amplitude_to_dbfs(0.0) == -90.0
        assert amplitude_to_dbfs(1.0) == 0.0
        assert amplitude_to_dbfs(0.0, floor_db=-60.0) == -60.0

        wav = tmp_path / "ok.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x00\x00\x00\x00")
        assert is_pcm_wav(wav, rate=48000, channels=2, sampwidth=2)
        assert not is_pcm_wav(wav, rate=16000, channels=1, sampwidth=2)
        assert not is_pcm_wav(tmp_path / "missing.wav")

    def test_segment_detector_handles_zero_preroll_and_max_cap(self) -> None:
        det = SegmentDetector(
            rate=16000,
            silence_rms=0.012,
            preroll_seconds=0.0,
            seg_end_silence=0.25,
            seg_max_seconds=0.5,
        )
        chunk = b"\x00" * 4000
        # Zero preroll must never raise IndexError when voice arrives.
        assert det.feed(0, chunk, 0.001, 1.0) is None
        assert det.feed(4000, chunk, 0.5, 1.1) is None
        assert det.feed(8000, chunk, 0.001, 1.2) is None
        seg = det.feed(12000, chunk, 0.001, 1.3)
        assert seg is not None
        assert seg.start == 4000
        assert seg.end == 16000
        assert abs(seg.close_seconds - 0.2) < 1e-6

        # Max segment cap cuts even continuous speech.
        det.reset()
        assert det.feed(0, chunk, 0.5, 2.0) is None
        assert det.feed(4000, chunk, 0.5, 2.1) is None
        assert det.feed(8000, chunk, 0.5, 2.2) is None
        capped = det.feed(12000, chunk, 0.5, 2.3)
        assert capped is not None
        assert capped.start == 0
        assert capped.end == 16000

    def test_mic_buffer_stop_wakes_waiter(self) -> None:
        mic = MicBuffer(FakeProc(FakeStdout(b"")))
        t0 = time.monotonic()
        threading.Timer(0.05, mic.stop).start()
        mic.wait(0, timeout=2.0)
        assert time.monotonic() - t0 < 0.5

    def test_clean_stop_does_not_log_capture_exited(self, logger: VoiceLogger) -> None:
        released = threading.Event()

        class _BlockingStdout:
            def read(self, n: int = -1) -> bytes:
                released.wait(timeout=1.0)
                return b""

        class _BlockingProc:
            returncode: int | None = None
            stdout = _BlockingStdout()

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                self.returncode = -15
                released.set()

        proc = _BlockingProc()
        mic = MicBuffer(proc, logger=logger).start()
        time.sleep(0.02)
        mic.stop()
        proc.terminate()
        mic.thread.join(timeout=1.0)
        assert not mic.dead
        assert not any("capture process exited" in m for _, m in logger.recent_entries())

    def test_min_voice_chunks_rejects_single_click_and_supports_custom_vad(self) -> None:
        class _ClickDetector(SpeechDetectorProto):
            def is_speech(self, data: bytes, level: float) -> bool:
                return level > 0.1

        det = SegmentDetector(
            rate=16000,
            silence_rms=0.012,
            preroll_seconds=0.125,
            seg_end_silence=0.25,
            seg_max_seconds=2.0,
            min_voice_chunks=2,
            speech_detector=_ClickDetector(),
        )
        chunk = b"\x00" * 4000
        # Single voiced frame followed by silence must NOT latch a segment.
        assert det.feed(0, chunk, 0.0, 1.0) is None
        assert det.feed(4000, chunk, 0.5, 1.1) is None
        assert det.feed(8000, chunk, 0.0, 1.2) is None
        assert det.feed(12000, chunk, 0.0, 1.3) is None

        # Two consecutive voiced frames latch with the full streak preserved, then silence closes.
        assert det.feed(16000, chunk, 0.5, 1.4) is None
        assert det.feed(20000, chunk, 0.5, 1.5) is None
        assert det.feed(24000, chunk, 0.0, 1.6) is None
        seg = det.feed(28000, chunk, 0.0, 1.7)
        assert seg is not None
        assert seg.start == 16000
        assert seg.end == 32000
