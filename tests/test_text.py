"""Tests for text heuristics, TTS sanitization, and timing formatting."""
from __future__ import annotations

import pytest

from pudgy.text import (
    fmt_timing,
    is_filler_only,
    needs_followup,
    needs_more_speech,
    speakable,
    split_sentences,
)


class TestNeedsMoreSpeech:
    @pytest.mark.parametrize(
        "text",
        [
            "set a timer for",
            "remind me to",
            "what's the weather in",
            "call my",
            "turn the lights on and",
            "add milk to the",
            "I want to know about",
            "Remind me TO",
            "what about the lights and!",
            "so I was thinking,",
            "call him at the-",
            "um",
            "uh",
            "hmm",
            "set a timer for um",
            "hold on",
            "let's see",
            "set a timer, you know",
            "set a timer...",
        ],
    )
    def test_incomplete_or_dangling(self, text: str) -> None:
        assert needs_more_speech(text)

    @pytest.mark.parametrize(
        "text",
        [
            "set a timer for noon",
            "what's the weather like",
            "turn it up",
            "call my wife",
            "play some music",
            "remind me to buy milk",
            "Set a timer for noon.",
            "",
            None,
            "   ",
            "...",
        ],
    )
    def test_complete_or_empty(self, text: str | None) -> None:
        assert not needs_more_speech(text)

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("Um.", True),
            ("uh, umm...", True),
            ("Hmm.", True),
            ("hold on", True),
            ("wait a sec.", True),
            ("let's see", True),
            ("Okay.", False),
            ("ok", False),
            ("yes", False),
            ("no", False),
            ("what's the weather like", False),
            ("...", False),
            ("", False),
            (None, False),
        ],
    )
    def test_is_filler_only(self, text: str | None, expected: bool) -> None:
        assert is_filler_only(text) is expected


class TestNeedsFollowup:
    @pytest.mark.parametrize(
        "text",
        [
            "Should I set it for noon?",
            "What did you mean?",
            "What time should I set it for?",
            "Need anything else?",
            "Would you like me to add that",
            "Do you want the reminder at noon",
            "Go ahead and tell me the time",
        ],
    )
    def test_questions_and_prompts_open_window(self, text: str) -> None:
        assert needs_followup(text)

    @pytest.mark.parametrize(
        "text",
        [
            "",
            None,
            "   ",
            "Reminder set for noon.",
            "Done, it's on your list.",
            "The weather is sunny and warm today.",
            "Okay.",
            "I saved your note.",
            "Okay. Just say the word when you need something.",
            "Done. Let me know if you need more.",
            "Done. Let me know if you need anything else.",
            "Sure, just tell me whenever you need something.",
            "x" * 200 + "? " + "y" * 200,
        ],
    )
    def test_closing_or_stale_question_does_not_open(self, text: str | None) -> None:
        assert not needs_followup(text)


def test_split_sentences() -> None:
    assert split_sentences("Okay, no problem. Any more? Yes!") == [
        "Okay, no problem.",
        "Any more?",
        "Yes!",
    ]
    assert split_sentences("Reminder for Dr. Smith at 1:30 p.m. tomorrow. Done.") == [
        "Reminder for Dr. Smith at 1:30 p.m. tomorrow.",
        "Done.",
    ]
    assert split_sentences("Meeting at 1:30 p.m. Bring laptop.") == [
        "Meeting at 1:30 p.m.",
        "Bring laptop.",
    ]
    assert split_sentences("Just one line") == ["Just one line"]
    assert split_sentences("   ") == []
    assert split_sentences(None) == []


class TestSpeakable:
    def test_strips_code_blocks_urls_and_markdown(self) -> None:
        raw = "# Title\n- **Bold** `code` and *italic* at https://example.com/a\n```py\nx=1\n```"
        assert speakable(raw) == "Title Bold code and italic at link"

    def test_preserves_negative_numbers_while_stripping_bullets(self) -> None:
        assert speakable("-5 degrees\n- bullet") == "-5 degrees bullet"

    def test_truncates_on_word_boundary(self) -> None:
        text = "hello world " * 10
        out = speakable(text, limit=25)
        assert len(out) <= 26
        assert out.endswith(".")
        assert not out.endswith(" .")

    def test_truncates_spaceless_token_safely(self) -> None:
        out = speakable("a" * 50, limit=10)
        assert out == ("a" * 10) + "."


class TestFmtTiming:
    def test_known_keys_keep_canonical_order(self) -> None:
        got = fmt_timing({"play": 3.1, "close": 0.35, "wake": 0.31, "chime": 1.3})
        assert got == "timing: close=0.35 wake=0.31 chime=1.30 play=3.10"

    def test_fup_chime_renders_after_play(self) -> None:
        got = fmt_timing({"fup_chime": 1.31, "play": 2.0, "cmd": 1.0})
        assert got == "timing: cmd=1.00 play=2.00 fup_chime=1.31"

    def test_unknown_keys_come_last_alphabetically(self) -> None:
        got = fmt_timing({"zeta": 1, "close": 0.5, "alpha": 2})
        assert got == "timing: close=0.50 alpha=2.00 zeta=1.00"

    def test_tag_and_empty_dict(self) -> None:
        assert fmt_timing({"cmd": 2.0}, " [2]") == "timing [2]: cmd=2.00"
        assert fmt_timing({}) == "timing:"
