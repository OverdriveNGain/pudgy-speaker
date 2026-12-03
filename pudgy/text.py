"""Pure text heuristics, TTS sanitization, and timing formatting."""
from __future__ import annotations

import re
from collections.abc import Mapping

from pudgy.config import TIMING_ORDER

# Words a command cannot plausibly end on: hearing one means whisper only got
# part of the sentence (usually because the user paused mid-phrase).
INCOMPLETE_TAIL: frozenset[str] = frozenset(
    (
        "a",
        "an",
        "the",
        "to",
        "for",
        "with",
        "my",
        "your",
        "of",
        "in",
        "on",
        "at",
        "and",
        "but",
        "or",
        "so",
        "because",
        "if",
        "when",
        "then",
        "than",
        "from",
        "about",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "that",
        "this",
        "please",
        "just",
    )
)

# Reply-text heuristic (Jeremy 2026-12-02, option 5a) deciding whether Pudgy's
# answer invites another spoken turn without the wake word.
FOLLOWUP_PHRASES: tuple[str, ...] = (
    "would you like",
    "do you want",
    "did you mean",
    "should i",
    "shall i",
    "want me to",
    "anything else",
    "let me know",
    "tell me",
    "say the word",
    "what time",
    "which one",
    "how many",
    "what else",
    "go ahead",
    "can you tell me",
    "what should",
    "when should",
)


def needs_more_speech(text: str | None) -> bool:
    """True when a command transcript looks cut off (Jeremy 2026-12-02).

    Used by the endpoint guard: empty text is NOT incomplete because holding the
    mic open on room noise would only add latency.
    """
    t = (text or "").strip()
    if not t:
        return False
    if t[-1] in ",-":
        return True
    words = re.findall(r"[a-z']+", t.lower())
    return bool(words) and words[-1] in INCOMPLETE_TAIL


def needs_followup(text: str | None) -> bool:
    """True when Pudgy's reply invites another spoken turn (Jeremy 2026-12-02)."""
    t = (text or "").strip().lower()
    if not t:
        return False
    if "?" in t[-120:]:
        return True
    return any(p in t for p in FOLLOWUP_PHRASES)


_ALWAYS_MERGE_ABBREV = re.compile(
    r"(?:^|\s)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|e\.g|i\.e)\.$",
    re.I,
)
_LOWER_MERGE_ABBREV = re.compile(r"(?:^|\s)(?:a\.m|p\.m|etc)\.$", re.I)


def split_sentences(text: str | None) -> list[str]:
    """Split a spoken reply on `.` / `!` / `?` boundaries without breaking abbreviations."""
    raw_parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]
    if len(raw_parts) <= 1:
        return raw_parts
    merged: list[str] = [raw_parts[0]]
    for nxt in raw_parts[1:]:
        prev = merged[-1]
        if _ALWAYS_MERGE_ABBREV.search(prev) or (
            _LOWER_MERGE_ABBREV.search(prev) and nxt[0].islower()
        ):
            merged[-1] = f"{prev} {nxt}"
        else:
            merged.append(nxt)
    return merged


def speakable(text: str, limit: int = 420) -> str:
    """Strip markdown and URLs so TTS does not read punctuation soup."""
    t = re.sub(r"```.*?```", " ", text, flags=re.S)
    t = re.sub(r"https?://\S+", "link", t)
    t = re.sub(r"^(?:[#>*\s]+|-\s+)+", "", t, flags=re.M)
    t = re.sub(r"[*_`]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        cut = t[:limit]
        idx = cut.rfind(" ")
        if idx > 0:
            cut = cut[:idx]
        t = cut + "."
    return t


def fmt_timing(parts: Mapping[str, float], tag: str = "") -> str:
    """Format one terse timing line, e.g. `timing: close=0.35 wake=0.31 chime=1.30`."""
    known = [k for k in TIMING_ORDER if k in parts]
    extra = sorted(k for k in parts if k not in TIMING_ORDER)
    body = " ".join(f"{k}={parts[k]:.2f}" for k in known + extra)
    return f"timing{tag}: {body}".rstrip()
