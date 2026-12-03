"""Tests for wake-word matching and wake-phrase stripping."""
from __future__ import annotations

import pytest

from pudgy.wake import is_wake, looks_like_wake_name, strip_wake


@pytest.mark.parametrize(
    "word",
    ["pudgy", "budgie", "paji", "pajima", "pudguru", "fudgy", "punchy", "pungi"],
)
def test_known_wake_variants(word: str) -> None:
    assert looks_like_wake_name(word)


def test_short_words_never_fuzzy_match() -> None:
    assert not looks_like_wake_name("pud")
    assert not looks_like_wake_name("hey")


def test_is_wake_requires_prefix_by_default() -> None:
    assert is_wake("Hey Pudgy")
    assert is_wake("Okay budgie")
    assert not is_wake("Pudgy")
    assert not is_wake("Pudgy remind me to call the dentist")


@pytest.mark.parametrize(
    "transcript",
    ["Thank you very much.", "Keep edgy", ""],
)
def test_background_speech_rejected(transcript: str) -> None:
    assert not is_wake(transcript)
    assert not is_wake(transcript, allow_bare=True)


def test_allow_bare_accepts_name_plus_command() -> None:
    assert is_wake("Pudgy remind me to call the dentist", allow_bare=True)
    assert is_wake("pudgy, what time is the meeting", allow_bare=True)


@pytest.mark.parametrize(
    "transcript",
    ["Pudgy", "Pudgy?", "pudgy go", "", "I'll give Pudgy.", "Look at my budget"],
)
def test_allow_bare_rejects_name_without_trailing_command(transcript: str) -> None:
    assert not is_wake(transcript, allow_bare=True)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hey pudgy set a timer", "set a timer"),
        ("So anyway hey pudgy set a timer", "set a timer"),
        ("Okay fudgy, turn it up", "turn it up"),
        ("Okay Pudgy, what time is it", "what time is it"),
        ("Hey budgie are you there", "are you there"),
        ("I'll give Pudgy.", ""),
        ("set a timer", "set a timer"),
    ],
)
def test_strip_wake(raw: str, expected: str) -> None:
    assert strip_wake(raw) == expected
