"""Tests for UnwokenNotifier rate limiting, deduplication, and error isolation."""
from __future__ import annotations

from collections.abc import Callable

import pytest

from pudgy.config import Settings
from pudgy.logging import VoiceLogger
from pudgy.notify import UnwokenNotifier


def _sender(sent: list[str]) -> Callable[[str], int]:
    def _send(msg: str) -> int:
        sent.append(msg)
        return 0

    return _send


class TestUnwokenNotifier:
    def test_fires_on_long_directed_or_action_phrase(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        sent: list[str] = []
        notifier = UnwokenNotifier(
            tmp_settings,
            logger,
            sender=_sender(sent),
            clock=lambda: 100.0,
        )
        assert notifier.notify("Pudgy, remind me to call the dentist", 3.4)
        assert len(sent) == 1
        assert "remind me to call the dentist" in sent[0]
        assert "no wake word" in sent[0]

        notifier.reset()
        assert notifier.notify("set a timer for noon", 3.0)
        assert len(sent) == 2

    def test_ignores_short_segments_and_ordinary_chatter(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        sent: list[str] = []
        notifier = UnwokenNotifier(
            tmp_settings,
            logger,
            sender=_sender(sent),
        )
        assert not notifier.notify("Pudgy remind me", 1.0)
        assert not notifier.notify("Thank you very much.", 4.0)
        assert not notifier.notify("The next hearing is on January 25th.", 4.0)
        assert not notifier.notify("That creative idea was rescheduled and cancelled.", 4.0)
        assert not notifier.notify("We can reset a password later.", 4.0)
        assert not notifier.notify("", 4.0)
        assert sent == []

    def test_action_phrase_word_boundaries_fire_on_real_commands(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        sent: list[str] = []
        now = [100.0]
        notifier = UnwokenNotifier(
            tmp_settings,
            logger,
            sender=_sender(sent),
            clock=lambda: now[0],
        )
        assert notifier.notify("create a reminder for tomorrow", 3.0)
        now[0] += tmp_settings.notify_rate + 1.0
        assert notifier.notify("cancel the morning alarm", 3.0)
        assert len(sent) == 2

    def test_rate_limit_and_duplicate_suppression_with_injected_clock(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        now = [0.0]
        sent: list[str] = []
        notifier = UnwokenNotifier(
            tmp_settings,
            logger,
            sender=_sender(sent),
            clock=lambda: now[0],
        )

        assert notifier.notify("Pudgy, remind me to call", 3.0)
        # Within rate window (even when first call happened at clock=0.0): suppressed.
        now[0] += 5.0
        assert not notifier.notify("Pudgy, set a timer", 3.0)

        # Past rate window, identical text within dup window: suppressed.
        now[0] += tmp_settings.notify_rate + 1.0
        assert not notifier.notify("Pudgy, remind me to call", 3.0)

        # Past dup window: accepted again, and expired entry evicted.
        now[0] += tmp_settings.notify_dup_window + 1.0
        assert notifier.notify("Pudgy, remind me to call", 3.0)
        assert len(sent) == 2

    def test_sender_exception_is_swallowed(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
    ) -> None:
        def boom(_msg: str) -> int:
            raise RuntimeError("telegram down")

        notifier = UnwokenNotifier(tmp_settings, logger, sender=boom, clock=lambda: 100.0)
        assert notifier.notify("Pudgy remind me", 3.0)
        assert any("notify: failed" in msg for _, msg in logger.recent_entries())

    def test_subprocess_sender_uses_configured_script(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: list[list[str]] = []

        class Res:
            returncode = 0

        def fake_run(argv: list[str], **kwargs: object) -> Res:
            seen.append(argv)
            return Res()

        monkeypatch.setattr("pudgy.notify.subprocess.run", fake_run)
        notifier = UnwokenNotifier(tmp_settings, logger, clock=lambda: 100.0)
        assert notifier.notify("Pudgy remind me", 3.0)
        assert seen and seen[0][1] == str(tmp_settings.notify_script_path)
