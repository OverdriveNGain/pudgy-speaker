"""Wake-word matching and wake-phrase stripping."""
from __future__ import annotations

import difflib
import re

# Whisper hears "pudgy" as many phonetic variants on a far-field mic (fudgy,
# budget, pudge). Accept close phonetic matches, but require a wake prefix
# unless allow_bare=True with trailing speech.
WAKE_VERIFY: tuple[str, ...] = (
    "pudgy",
    "pudgie",
    "pudge",
    "pudgi",
    "budgy",
    "budgie",
    "paji",
    "pajee",
    "pajima",
    "pujee",
    "pudguru",
    "pudgee",
    "pud you",
    "pud u",
    "put your",
    "puddy",
    "puddi",
    "budge",
    "fudgy",
    "fudge",
    "budget",
    "pudg",
    "pooja",
    "puggy",
)

WAKE_PREFIX: tuple[str, ...] = ("hey", "hay", "hi", "okay", "ok", "okey", "yo")


def looks_like_wake_name(word: str) -> bool:
    """True when a word is (or sounds enough like) the wake name.

    Shared by is_wake() and strip_wake() so the two can never drift apart.
    """
    if word in WAKE_VERIFY:
        return True
    if len(word) < 4:
        return False
    return any(
        difflib.SequenceMatcher(None, word, target).ratio() >= 0.66
        for target in ("pudgy", "pudge")
    )


def is_wake(text: str, allow_bare: bool = False) -> bool:
    """True when a transcript is addressed to Pudgy.

    Two acceptance paths (Jeremy 2026-12-03, review P0-1):
      * prefix + name, e.g. "hey pudgy", "okay budgie".
      * name only, ONLY when `allow_bare` is set and there is real speech (>= 2
        words) after the name: "Pudgy, remind me..." passes, while bare "Pudgy"
        stays rejected.
    """
    words = re.findall(r"[a-z']+", text.lower())
    has_name = any(looks_like_wake_name(w) for w in words)
    if not has_name:
        return False
    if any(w in WAKE_PREFIX for w in words):
        return True
    if not allow_bare:
        return False
    return len(strip_wake(text).split()) >= 2


def strip_wake(text: str) -> str:
    """Drop wake prefix plus the (fuzzy-mangled) wake name from a transcript."""
    out: list[str] = []
    dropped_prefix = False
    dropped_name = False
    for word in text.split():
        clean = re.sub(r"[^a-z']", "", word.lower())
        if not dropped_prefix and clean in WAKE_PREFIX:
            dropped_prefix = True
            continue
        if not dropped_name and looks_like_wake_name(clean):
            dropped_name = True
            continue
        out.append(word)
    return " ".join(out).strip(" ,.?!")
