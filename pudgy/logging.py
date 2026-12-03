"""Thread-safe file logger with rotation and an in-memory UI ring buffer."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path


class VoiceLogger:
    """Append-only rotating log backed by an in-memory ring for the dev UI."""

    def __init__(
        self,
        log_path: Path,
        *,
        max_bytes: int = 5 * 1024 * 1024,
        ring_max: int = 400,
        console: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._log_path = log_path
        self._max_bytes = max_bytes
        self._console = console
        self._clock = clock
        self._lock = threading.Lock()
        self._ring: deque[tuple[float, str]] = deque(maxlen=ring_max)

    @property
    def log_path(self) -> Path:
        return self._log_path

    def set_console(self, enabled: bool) -> None:
        """Enable or mute stdout echo (muted while the curses dashboard owns the terminal)."""
        with self._lock:
            self._console = bool(enabled)

    def recent_entries(self) -> list[tuple[float, str]]:
        """Return a thread-safe snapshot of `(timestamp, message)` pairs."""
        with self._lock:
            return list(self._ring)

    def log(self, msg: str) -> None:
        """Append one timestamped entry to the log file, rotating past `max_bytes`."""
        now = self._clock()
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        line = f"{stamp} {msg}"
        with self._lock:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._console:
                print(line, flush=True)
            # Timestamp kept out of the ring message so the UI never double-stamps.
            self._ring.append((now, msg))
            try:
                if self._log_path.exists() and self._log_path.stat().st_size > self._max_bytes:
                    rotated = self._log_path.with_name(self._log_path.name + ".1")
                    os.replace(self._log_path, rotated)
            except OSError:
                pass
            with self._log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
