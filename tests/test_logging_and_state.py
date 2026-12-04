"""Tests for VoiceLogger rotation/ring buffer and thread-safe LoopState."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from pudgy.config import Phase
from pudgy.logging import VoiceLogger
from pudgy.state import LoopSnapshot, LoopState, StatePublisher, read_published_state


class TestVoiceLogger:
    def test_writes_file_and_ring_without_double_timestamp(
        self,
        tmp_path: Path,
        capsys: object,
    ) -> None:
        log_path = tmp_path / "voice" / "listen.log"
        logger = VoiceLogger(log_path, console=True, clock=lambda: 1700000000.0)
        logger.log("run: started")
        logger.set_console(False)
        logger.log("WAKE: 'hey pudgy'")

        content = log_path.read_text(encoding="utf-8").splitlines()
        assert len(content) == 2
        assert content[0].endswith(" run: started")
        assert content[1].endswith(" WAKE: 'hey pudgy'")

        entries = logger.recent_entries()
        assert entries == [(1700000000.0, "run: started"), (1700000000.0, "WAKE: 'hey pudgy'")]

    def test_rotates_when_exceeding_max_bytes(self, tmp_path: Path) -> None:
        log_path = tmp_path / "listen.log"
        logger = VoiceLogger(log_path, max_bytes=30, console=False)
        logger.log("first line long enough to exceed 30 bytes")
        logger.log("second line triggers rotation")

        rotated = tmp_path / "listen.log.1"
        assert rotated.exists()
        assert "first line" in rotated.read_text(encoding="utf-8")
        assert "second line" in log_path.read_text(encoding="utf-8")


class TestLoopState:
    def test_phase_transitions_and_timestamp(self) -> None:
        now = [100.0]
        st = LoopState(clock=lambda: now[0])
        assert st.snapshot().phase == Phase.IDLE

        now[0] = 105.0
        st.set_phase(Phase.SPEAK)
        first_at = st.snapshot().phase_at
        assert first_at == 105.0

        now[0] = 110.0
        st.set_phase(Phase.SPEAK)
        assert st.snapshot().phase_at == first_at

        st.set_phase(Phase.CAPTURE)
        assert st.snapshot().phase == Phase.CAPTURE
        assert st.snapshot().phase_at == 110.0

    def test_level_updates_peak_decays_and_resets(self) -> None:
        st = LoopState()
        st.observe_level(0.5)
        snap = st.snapshot()
        assert snap.level == 0.5
        assert snap.peak == 0.5

        for _ in range(5):
            st.observe_level(0.0)
        decayed = st.snapshot().peak
        assert 0.0 < decayed < 0.5

        st.reset_meter()
        snap = st.snapshot()
        assert snap.level == 0.0
        assert snap.peak == 0.0

    def test_snapshot_is_a_copy(self) -> None:
        st = LoopState()
        st.set_reply("hello", {"cmd": 1.0})
        st.set_wake_detector("onnx:pudgy")
        st.set_wake_score(0.84)
        st.set_wake_words(("hey pudgy", "hello pudgy"))
        snap = st.snapshot()
        snap.timings["cmd"] = 99.0
        assert st.snapshot().timings["cmd"] == 1.0
        assert st.snapshot().turn == 1
        assert snap.wake_detector == "onnx:pudgy"
        assert snap.last_wake_score == 0.84
        assert snap.wake_words == ("hey pudgy", "hello pudgy")
        dumped = snap.to_dict()
        assert dumped["phase"] == "idle"
        assert dumped["wake_detector"] == "onnx:pudgy"
        assert dumped["last_wake_score"] == 0.84
        assert dumped["wake_words"] == ["hey pudgy", "hello pudgy"]

    def test_concurrent_writers(self) -> None:
        st = LoopState()

        def worker(n: int) -> None:
            for i in range(200):
                st.observe_level(i / 200)
                st.set_transcript(f"t{n}-{i}")
                st.snapshot()
                if i % 50 == 0:
                    time.sleep(0)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert st.snapshot().level >= 0.0

    def test_snapshot_round_trip_and_state_publisher(self, tmp_path: Path) -> None:
        st = LoopState(agent="agent:main:voice")
        st.set_backend("linux ALSA hw:1,0", "hw:1,0")
        st.set_phase(Phase.SPEAK)
        st.observe_level(0.4)
        st.set_wake_detector("onnx:pudgy_hey_okay, pudgy_hello")
        st.set_wake_score(0.95)
        st.set_wake_words(("hey pudgy", "okay pudgy", "hello pudgy"))
        st.set_reply("Here you go.", {"cmd": 0.9, "play": 1.2})

        snap = st.snapshot()
        restored = LoopSnapshot.from_dict(snap.to_dict())
        assert restored.phase == Phase.SPEAK
        assert restored.wake_detector == snap.wake_detector
        assert restored.last_wake_score == snap.last_wake_score
        assert restored.wake_words == snap.wake_words
        assert restored.timings == {"cmd": 0.9, "play": 1.2}

        state_file = tmp_path / "state" / "state.json"
        assert read_published_state(state_file) is None
        pub = StatePublisher(
            st,
            state_file,
            meta={"silence_rms": 0.015, "wake_threshold": 0.8, "vad_enabled": False},
            interval=0.05,
        ).start()
        try:
            pub.write_once()
            loaded = read_published_state(state_file)
            assert loaded is not None
            assert loaded.snapshot.reply == "Here you go."
            assert loaded.snapshot.stopping is False
            assert loaded.silence_rms == 0.015
            assert loaded.wake_threshold == 0.8
            assert loaded.vad_enabled is False
        finally:
            st.set_stopping(True)
            pub.stop()

        stopped = read_published_state(state_file)
        assert stopped is not None
        assert stopped.snapshot.stopping is True

        state_file.write_text("{corrupt", encoding="utf-8")
        assert read_published_state(state_file) is None
