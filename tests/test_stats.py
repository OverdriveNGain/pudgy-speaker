"""Tests for `pudgy.stats` listen.log analytics."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pudgy.stats import format_stats, iter_log_lines, parse_log_stats

SAMPLE_LOG = [
    "2026-12-01 10:00:00 heard (no wake): 'Old chatter.'\n",
    "2026-12-02 12:00:00 heard (no wake): 'Thank you.'\n",
    "2026-12-02 12:00:05 heard (no wake): 'Thank you.'\n",
    "2026-12-02 12:01:00 WAKE: 'Hey Pudgy'\n",
    "2026-12-02 12:01:04 timing: close=0.35 wake=0.30 chime=1.30 cmd=1.20 "
    "ack=1.00 agent=2.00 tts=0.50 play=2.10\n",
    "2026-12-03 09:00:00 WAKE: 'Okay pudgy'\n",
    "2026-12-03 09:00:03 timing (cancelled): close=0.40 wake=0.40 chime=1.30 "
    "cmd=2.00 cmd_dec=0.00\n",
    "2026-12-03 09:05:00 WAKE: 'Hey pudgy, time'\n",
    "2026-12-03 09:05:04 timing: close=0.38 wake=0.50 cmd=0.00 ack=1.00 "
    "agent=3.00 tts=1.50 play=1.80\n",
]


class TestVoiceStats:
    def test_parses_counts_percentiles_and_rejections(self) -> None:
        stats = parse_log_stats(SAMPLE_LOG)
        assert stats.wakes == 3
        assert stats.unwoken == 3
        assert abs(stats.wake_hit_rate - 0.5) < 1e-6
        assert stats.completed_turns == 2
        assert stats.cancelled_turns == 1
        assert stats.top_rejected[0] == ("Thank you.", 2)
        assert stats.timings["wake"].count == 3
        assert abs(stats.timings["wake"].p50 - 0.40) < 1e-6
        assert stats.timings["wake"].p90 > 0.45

        text = format_stats(stats)
        assert "hit_rate: 50.0%" in text
        assert "2x  Thank you." in text

    def test_days_filter_excludes_older_entries(self) -> None:
        now = datetime(2026, 12, 3, 12, 0, 0)
        stats = parse_log_stats(SAMPLE_LOG, days=2, now=now)
        assert stats.wakes == 3
        assert stats.unwoken == 2
        assert all(msg != "Old chatter." for msg, _ in stats.top_rejected)

    def test_unescapes_repr_reads_rotated_log_and_tracks_safety_barge_in(
        self, tmp_path: Path
    ) -> None:
        rotated = tmp_path / "listen.log.1"
        current = tmp_path / "listen.log"
        rotated.write_text(
            "2026-12-03 08:00:00 heard (no wake): 'don\\'t stop'\n"
            "2026-12-03 08:00:30 WAKE (onnx): 'hey_pudgy' score=0.92\n"
            "2026-12-03 08:01:00 barge-in: 'stop'\n",
            encoding="utf-8",
        )
        current.write_text(
            "2026-12-03 08:02:00 safety: confirmed\n"
            "2026-12-03 08:03:00 safety: cancelled ('no')\n",
            encoding="utf-8",
        )
        stats = parse_log_stats(iter_log_lines(current))
        assert stats.wakes == 1
        assert stats.top_rejected == [("don't stop", 1)]
        assert stats.barge_ins == 1
        assert stats.safety_confirmed == 1
        assert stats.safety_cancelled == 1
        report = format_stats(stats)
        assert "barge_ins: 1" in report
        assert "safety_confirmed: 1" in report
        assert "safety_cancelled: 1" in report
