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
    "puddy",
    "puddi",
    "budge",
    "fudgy",
    "fudge",
    "budget",
    "pudg",
    "pooja",
    "puggy",
    "punchy",
    "pungi",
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
    """Return only the tokens strictly after the wake name (or the whole command if absent)."""
    words = text.split()
    for idx, word in enumerate(words):
        clean = re.sub(r"[^a-z']", "", word.lower())
        if looks_like_wake_name(clean):
            return " ".join(words[idx + 1 :]).strip(" ,.?!")
    return " ".join(words).strip(" ,.?!")
