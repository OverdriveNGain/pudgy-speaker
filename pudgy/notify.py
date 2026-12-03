"""Heard-but-not-woken Telegram notifier (Jeremy 2026-12-03, review P0-1)."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from collections.abc import Callable

from pudgy.config import Settings
from pudgy.logging import VoiceLogger
from pudgy.wake import looks_like_wake_name

UNWOKEN_PHRASES: tuple[str, ...] = (
    "remind me",
    "set a",
    "create a",
    "schedule a",
    "what time",
    "add a",
    "cancel the",
    "cancel my",
    "cancel that",
    "cancel this",
)
_UNWOKEN_RE = re.compile(
    r"\b(?:remind me|set a|create a|schedule a|add a|cancel (?:the|my|that|this)|what time)\b"
)

UNWOKEN_BODY: str = (
    "Pudgy heard this but no wake word was detected, so nothing "
    'was saved:\n\n"{}"\n\nSay "hey pudgy" first.'
)


class UnwokenNotifier:
    """Rate-limited, deduplicated Telegram alert for missed directed speech."""

    def __init__(
        self,
        settings: Settings,
        logger: VoiceLogger,
        *,
        sender: Callable[[str], int] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._sender = sender
        self._clock = clock
        self._last: float | None = None
        self._seen: dict[str, float] = {}

    def reset(self) -> None:
        """Reset rate-limit and dedup state."""
        self._last = None
        self._seen.clear()

    def _send(self, text: str) -> int:
        """Deliver one notification; never raises, returns the exit code."""
        msg = UNWOKEN_BODY.format(text)
        try:
            if self._sender is not None:
                return int(self._sender(msg))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self._settings.notify_script_path),
                    self._settings.notify_chat_id,
                    msg,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=15,
            )
            return proc.returncode
        except Exception as exc:  # a notifier must never kill the voice loop
            self._logger.log(f"notify: failed: {exc}")
            return -1

    def notify(self, text: str, speech_seconds: float) -> bool:
        """Send 'heard but not woken' once; True when a message was attempted."""
        cleaned = (text or "").strip()
        if not cleaned or speech_seconds < self._settings.notify_min_speech:
            return False
        lower = cleaned.lower()
        words = re.findall(r"[a-z']+", lower)
        directed = any(looks_like_wake_name(w) for w in words) or (
            _UNWOKEN_RE.search(lower) is not None
        )
        if not directed:
            return False

        now = self._clock()
        if self._last is not None and now - self._last < self._settings.notify_rate:
            self._logger.log(f"notify: suppressed (rate limit) {cleaned!r}")
            return False

        key = " ".join(lower.split())
        last_seen = self._seen.get(key)
        if last_seen is not None and now - last_seen < self._settings.notify_dup_window:
            self._logger.log(f"notify: suppressed (duplicate) {cleaned!r}")
            return False

        self._last = now
        self._seen[key] = now
        expired = [
            k
            for k, ts in self._seen.items()
            if now - ts > self._settings.notify_dup_window
        ]
        for old in expired:
            self._seen.pop(old, None)

        rc = self._send(cleaned)
        self._logger.log(
            f"notify: sent rc={rc} speech={speech_seconds:.1f}s text={cleaned!r}"
        )
        return True
