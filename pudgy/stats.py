"""Log summary analytics for wake hit rate, latency percentiles, and near-misses."""
from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pudgy.config import TIMING_ORDER

_STAMP_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) (.*)$")
_HEARD_RE = re.compile(r"""^heard \(no wake\): ('.*'|".*")$""")
_TIMING_RE = re.compile(r"^timing(?: \[\d+\]| \(cancelled\))?: (.*)$")
_KV_RE = re.compile(r"([a-z0-9_]+)=([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class MetricSummary:
    """Count and latency percentiles (seconds) for one timing key."""

    count: int
    p50: float
    p90: float


@dataclass(frozen=True)
class VoiceStats:
    """Aggregated metrics parsed from `listen.log`."""

    wakes: int
    unwoken: int
    completed_turns: int
    cancelled_turns: int
    wake_hit_rate: float
    timings: dict[str, MetricSummary]
    top_rejected: list[tuple[str, int]]
    barge_ins: int = 0
    safety_confirmed: int = 0
    safety_cancelled: int = 0


def iter_log_lines(log_path: Path) -> Iterator[str]:
    """Yield log lines from rotated `log.1` (if present) followed by `log_path`."""
    rotated = log_path.with_name(log_path.name + ".1")
    for candidate in (rotated, log_path):
        if candidate.exists():
            with candidate.open(encoding="utf-8", errors="replace") as fh:
                yield from fh


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def _unquote_repr(raw: str) -> str:
    try:
        val = ast.literal_eval(raw)
        if isinstance(val, str):
            return val
    except (SyntaxError, ValueError):
        pass
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw[1:-1]
    return raw


def parse_log_stats(
    lines: Iterable[str],
    *,
    days: int | None = None,
    now: datetime | None = None,
) -> VoiceStats:
    """Parse `listen.log` lines into wake, turn, latency, and rejection statistics."""
    cutoff: datetime | None = None
    if days is not None:
        ref = now or datetime.now()
        cutoff = ref - timedelta(days=days)

    wakes = 0
    unwoken = 0
    completed_turns = 0
    cancelled_turns = 0
    barge_ins = 0
    safety_confirmed = 0
    safety_cancelled = 0
    samples: dict[str, list[float]] = {}
    rejected: Counter[str] = Counter()

    for raw in lines:
        line = raw.rstrip("\n")
        m_stamp = _STAMP_RE.match(line)
        if not m_stamp:
            continue
        stamp_str, body = m_stamp.groups()
        if cutoff is not None:
            try:
                ts = datetime.strptime(stamp_str, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if ts < cutoff:
                continue

        if body.startswith("WAKE: ") or body.startswith("WAKE (onnx): "):
            wakes += 1
        elif body.startswith("heard (no wake): "):
            unwoken += 1
            m_heard = _HEARD_RE.match(body)
            if m_heard:
                rejected[_unquote_repr(m_heard.group(1))] += 1
        elif body.startswith("barge-in:"):
            barge_ins += 1
        elif body == "safety: confirmed":
            safety_confirmed += 1
        elif body.startswith("safety: cancelled"):
            safety_cancelled += 1
        elif body.startswith("timing"):
            if body.startswith("timing (cancelled):"):
                cancelled_turns += 1
            else:
                completed_turns += 1
            m_timing = _TIMING_RE.match(body)
            if m_timing:
                for key, val in _KV_RE.findall(m_timing.group(1)):
                    samples.setdefault(key, []).append(float(val))

    total_segments = wakes + unwoken
    wake_hit_rate = (wakes / total_segments) if total_segments else 0.0
    summaries: dict[str, MetricSummary] = {}
    ordered_keys = [k for k in TIMING_ORDER if k in samples] + sorted(
        k for k in samples if k not in TIMING_ORDER
    )
    for k in ordered_keys:
        vals = sorted(samples[k])
        summaries[k] = MetricSummary(
            count=len(vals),
            p50=_percentile(vals, 0.50),
            p90=_percentile(vals, 0.90),
        )

    return VoiceStats(
        wakes=wakes,
        unwoken=unwoken,
        completed_turns=completed_turns,
        cancelled_turns=cancelled_turns,
        wake_hit_rate=wake_hit_rate,
        timings=summaries,
        top_rejected=rejected.most_common(10),
        barge_ins=barge_ins,
        safety_confirmed=safety_confirmed,
        safety_cancelled=safety_cancelled,
    )


def format_stats(stats: VoiceStats) -> str:
    """Format `VoiceStats` into a compact CLI report."""
    lines = [
        f"wakes: {stats.wakes}  unwoken: {stats.unwoken}  "
        f"hit_rate: {stats.wake_hit_rate * 100:.1f}%  "
        f"turns: {stats.completed_turns}  cancelled: {stats.cancelled_turns}",
    ]
    if stats.barge_ins or stats.safety_confirmed or stats.safety_cancelled:
        lines.append(
            f"barge_ins: {stats.barge_ins}  "
            f"safety_confirmed: {stats.safety_confirmed}  "
            f"safety_cancelled: {stats.safety_cancelled}"
        )
    if stats.timings:
        lines.append("latencies (seconds):")
        for k, s in stats.timings.items():
            lines.append(f"  {k:<10} n={s.count:<4} p50={s.p50:.2f}s  p90={s.p90:.2f}s")
    if stats.top_rejected:
        lines.append("top heard (no wake):")
        for text, count in stats.top_rejected:
            lines.append(f"  {count:3d}x  {text}")
    return "\n".join(lines)
