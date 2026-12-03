"""Tests for voice-session safety guardrails."""
from __future__ import annotations

import pytest

from pudgy.safety import is_affirmative, is_barge_in_stop, is_destructive_command


@pytest.mark.parametrize(
    "cmd",
    [
        "delete all my reminders",
        "remove the dentist event",
        "send an email to Bob",
        "send message to Alice",
        "pay my credit card bill",
        "transfer 500 dollars",
        "shut down the server",
        "reboot now",
    ],
)
def test_destructive_commands_detected(cmd: str) -> None:
    assert is_destructive_command(cmd)


@pytest.mark.parametrize(
    "cmd",
    [
        "what time is it",
        "set a timer for ten minutes",
        "remind me to buy milk",
        "what is the weather today",
        "",
    ],
)
def test_safe_commands_not_flagged(cmd: str) -> None:
    assert not is_destructive_command(cmd)


@pytest.mark.parametrize("reply", ["yes", "Yes, please", "yeah go ahead", "confirm", "okay"])
def test_affirmative_responses(reply: str) -> None:
    assert is_affirmative(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "no",
        "cancel",
        "don't do that",
        "",
        "maybe later",
        "no, okay, cancel",
        "don't do it",
        "not sure",
        "no, don't go ahead",
        "wait, okay",
        "never mind, sure",
    ],
)
def test_negative_or_ambiguous_responses_denied(reply: str) -> None:
    assert not is_affirmative(reply)


def test_barge_in_stop_matches_stop_phrases_or_wake() -> None:
    assert is_barge_in_stop("stop")
    assert is_barge_in_stop("never mind")
    assert is_barge_in_stop("hey pudgy")
    assert not is_barge_in_stop("hello there")
    assert not is_barge_in_stop("")
