"""Voice-session safety guardrails: destructive command detection and barge-in."""
from __future__ import annotations

import re

from pudgy.wake import is_wake

_DESTRUCTIVE_RE = re.compile(
    r"\b(?:"
    r"delete|remove|erase|wipe|format|"
    r"send\s+(?:an?\s+|the\s+)?(?:email|message|text|telegram)|"
    r"transfer|pay\s+(?:my|the|\$|\d)|"
    r"shut\s?down|reboot"
    r")\b",
    re.I,
)

_AFFIRMATIVE_RE = re.compile(
    r"\b(?:yes|yeah|yep|yup|confirm|confirmed|go ahead|do it|proceed|sure|ok|okay)\b",
    re.I,
)

_NEGATIVE_RE = re.compile(
    r"\b(?:no|nope|nah|not|don'?t|do\s+not|cancel|cancelled|stop|never|abort|wait)\b",
    re.I,
)

_BARGE_STOP_RE = re.compile(
    r"\b(?:stop|cancel|quiet|shut up|never\s?mind)\b",
    re.I,
)


def is_destructive_command(text: str) -> bool:
    """True when a spoken command requests a destructive or external side-effect action."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return _DESTRUCTIVE_RE.search(cleaned) is not None


def is_affirmative(text: str) -> bool:
    """True when a follow-up response clearly confirms an action without negation."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if _NEGATIVE_RE.search(cleaned) is not None:
        return False
    return _AFFIRMATIVE_RE.search(cleaned) is not None


def is_barge_in_stop(text: str) -> bool:
    """True when speech heard during TTS playback asks Pudgy to stop."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return is_wake(cleaned) or (_BARGE_STOP_RE.search(cleaned) is not None)
