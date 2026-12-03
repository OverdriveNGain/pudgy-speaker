"""Configuration, constants, and typed state enums for the Pudgy voice loop."""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal


class Phase(str, Enum):
    """State machine phases exposed to logs and the dev dashboard."""

    IDLE = "idle"
    WAKE = "wake heard"
    CAPTURE = "capturing"
    THINK = "thinking"
    SPEAK = "speaking"
    FOLLOWUP = "followup window"
    CANCELLED = "cancelled"
    STOPPING = "stopping"


ChimeDirection = Literal["up", "down", "ack"]

# "fup_chime" sits right after "play": both are pure speaker time on the same
# turn (the follow-up cue is played as the reply audio ends). 2026-12-03.
TIMING_ORDER: tuple[str, ...] = (
    "close",
    "wake",
    "chime",
    "cmd",
    "cmd_dec",
    "ack",
    "agent",
    "overlap",
    "tts",
    "play",
    "fup_chime",
)

DEFAULT_AGENT_CMD: str = "openclaw agent --session-key {session} --message {message} --json"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings and empirically tuned thresholds."""

    repo_dir: Path
    state_dir: Path
    workspace_dir: Path
    log_path: Path
    piper_model_path: Path
    notify_script_path: Path

    # Audio capture / buffering
    card: str = "hw:1,0"
    rate: int = 16000
    chunk_bytes: int = 4000  # 125 ms of 16k mono s16le
    silence_rms: float = 0.012  # ~ -38 dBFS
    preroll_seconds: float = 0.30  # audio kept before the level trigger
    buffer_seconds: float = 45.0  # rolling mic buffer (transcribe/chime windows live here)

    # Chimes
    chime_ver: str = "v5-ack"  # bump whenever a chime recipe changes
    chime_volume: float = 0.6  # -4.5 dB, Jeremy 2026-12-02: 20% perceived quieter
    # 2026-12-03: rc recorded for the follow-up cue when chime() itself raised (a
    # player failure still opens the window; the cue is a nicety, the turn is not).
    fup_chime_rc_fail: int = -1

    # Whisper models
    wake_model_name: str = "tiny.en"  # wake check (fast)
    cmd_model_name: str = "base.en"  # command transcription (accurate)

    # Capture & follow-up endpointing
    cmd_min_speech: float = 0.35  # seconds of speech before a command counts
    cmd_max: float = 12.0
    # 2.0s was very conservative (Alexa-class endpointing is ~0.6-1.0s). The gate
    # decodes at cmd_end_silence and, when the transcript looks unfinished, holds
    # open up to cmd_end_silence_max and re-decodes once (Jeremy 2026-12-02).
    cmd_end_silence: float = 1.2
    cmd_end_silence_max: float = 2.8
    # 2026-12-03 (review P0-2): with a confirmed wake and nothing said at all, the
    # gate used to hold the mic for 6s before giving up, which reads as frozen
    # hardware (Jeremy: the device looked dead). 2.0s is the ceiling for "nothing
    # said"; the softer "started but trailed off" case is already covered by
    # followup_window.
    cmd_empty_max: float = 2.0
    # NB: silence constants are compared against a counter that grows in whole
    # chunk_bytes steps (0.125s), so the *effective* cut is the first multiple
    # of 0.125 at or above the constant: 0.35 -> 0.375s, 0.30 -> 0.375s.
    seg_end_silence: float = 0.35  # silence that ends a speech segment (was 0.55)
    seg_max_seconds: float = 8.0
    followup_window: float = 4.0  # Jeremy 2026-12-02: 4s to start a follow-up turn
    wake_cooldown: float = 2.0
    sentence_gap: float = 0.30  # silence between spoken sentences (Jeremy 2026-12-02)

    # Logging
    log_max_bytes: int = 5 * 1024 * 1024  # rotate listen.log once it passes this
    log_ring_max: int = 400

    # Agent bridge
    agent_key: str = "agent:main:voice"
    agent_cmd_template: str = DEFAULT_AGENT_CMD
    mock_agent: bool = False
    agent_timeout: float = 180.0

    # Heard-but-not-woken notifier (Jeremy 2026-12-03, review P0-1)
    notify_chat_id: str = "726163413"
    notify_min_speech: float = 2.5  # shorter blips are not worth a message
    notify_rate: float = 30.0  # at most one notification per 30s
    notify_dup_window: float = 600.0  # identical text inside 10 min is dropped

    @property
    def bytes_per_second(self) -> int:
        """Bytes per second for 16-bit mono PCM at `self.rate`."""
        return self.rate * 2

    @property
    def chunk_seconds(self) -> float:
        """Duration of one `chunk_bytes` frame in seconds."""
        return self.chunk_bytes / self.bytes_per_second

    @property
    def chime_up_path(self) -> Path:
        return self.state_dir / "chime-up.wav"

    @property
    def chime_down_path(self) -> Path:
        return self.state_dir / "chime-down.wav"

    @property
    def chime_ack_path(self) -> Path:
        return self.state_dir / "chime-ack.wav"

    @classmethod
    def from_env(
        cls,
        repo_dir: Path | None = None,
        *,
        agent_cmd: str | None = None,
        mock_agent: bool = False,
    ) -> Settings:
        """Build Settings from default repo layout and environment variables."""
        root = (repo_dir or Path(__file__).resolve().parent.parent).resolve()
        state_dir = root / "state" / "voice"
        workspace_dir = Path("~/.openclaw/workspace").expanduser()
        agent_key = os.environ.get("PUDGY_AGENT_SESSION", "agent:main:voice")
        return cls(
            repo_dir=root,
            state_dir=state_dir,
            workspace_dir=workspace_dir,
            log_path=state_dir / "listen.log",
            piper_model_path=state_dir / "piper" / "en_US-ryan-medium.onnx",
            notify_script_path=workspace_dir / "scripts" / "telegram_send.py",
            agent_key=agent_key,
            agent_cmd_template=agent_cmd or DEFAULT_AGENT_CMD,
            mock_agent=bool(mock_agent),
        )
