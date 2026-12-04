"""Configuration, constants, env/TOML overrides, and typed state enums."""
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
LevelMode = Literal["peak", "rms"]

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


def _strip_toml_comment(raw: str) -> str:
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote == '"':
            escaped = True
            continue
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if ch == "#" and in_quote is None:
            return raw[:idx]
    return raw


def _parse_toml_scalar(raw: str) -> object:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if any(c in val for c in (".", "e", "E")):
            return float(val)
        return int(val)
    except ValueError:
        return val


def _load_toml_overrides(path: Path) -> dict[str, object]:
    """Read flat `key = value` pairs from an optional TOML file (Python 3.10+ safe)."""
    if not path.is_file():
        return {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    out: dict[str, object] = {}
    for line in lines:
        cleaned = _strip_toml_comment(line).strip()
        if not cleaned or cleaned.startswith("["):
            continue
        if "=" not in cleaned:
            continue
        key, raw_val = cleaned.split("=", 1)
        k = key.strip()
        if k:
            out[k] = _parse_toml_scalar(raw_val)
    return out


def _as_bool(val: object, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _as_float(val: object, default: float) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip())
        except ValueError:
            return default
    return default


def _as_int(val: object, default: int) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            return default
    return default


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
    card_match: str = "EMEET"
    rate: int = 16000
    chunk_bytes: int = 4000  # 125 ms of 16k mono s16le
    silence_rms: float = 0.012  # ~ -38 dBFS
    level_mode: LevelMode = "peak"
    min_voice_chunks: int = 1
    vad_enabled: bool = True
    vad_threshold: float = 0.5
    vad_model_path: Path | None = None
    wake_onnx_path: Path | None = None
    wake_active: str | None = None
    wake_threshold: float = 0.8
    preroll_seconds: float = 0.30  # audio kept before the level trigger
    buffer_seconds: float = 45.0  # rolling mic buffer (transcribe/chime windows live here)

    # Chimes & playback keepalive (keeps USB speakerphone amp awake)
    chime_ver: str = "v7-short-ack"  # bump whenever a chime recipe changes
    chime_volume: float = 0.6  # -4.5 dB, Jeremy 2026-12-02: 20% perceived quieter
    audio_keepalive: bool = True
    keepalive_dither: int = 1  # 16-bit LSB amplitude (0 = zeros, 1 ~= -90 dBFS)
    # 2026-12-03: rc recorded for the follow-up cue when chime() itself raised (a
    # player failure still opens the window; the cue is a nicety, the turn is not).
    fup_chime_rc_fail: int = -1

    # Whisper models & fast local latency options
    wake_model_name: str = "tiny.en"  # wake check (fast)
    cmd_model_name: str = "base.en"  # command transcription (accurate)
    cmd_beam_size: int = 1
    cmd_vad_filter: bool = False
    piper_warm: bool = True
    ack_overlap_stt: bool = True

    # Capture & follow-up endpointing (+ Smart Turn v3 prosody detector)
    turn_enabled: bool = True
    turn_threshold: float = 0.5
    turn_pause_check: float = 0.55  # pause before Smart Turn prosody check
    turn_model_path: Path | None = None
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

    # Interactive & safety guardrails
    barge_in: bool = False
    confirm_destructive: bool = True
    translate_cmd: str | None = None

    # Logging
    log_max_bytes: int = 5 * 1024 * 1024  # rotate listen.log once it passes this
    log_ring_max: int = 400

    # Agent bridge
    agent_key: str = "agent:main:voice"
    agent_cmd_template: str = DEFAULT_AGENT_CMD
    mock_agent: bool = False
    agent_timeout: float = 180.0

    # TypeSafe AI Jev follow-up decider (auto-uses TYPESAFE_API_KEY or OPENROUTER_API_KEY)
    jev_enabled: bool = True
    jev_model: str | None = None
    jev_url: str | None = None
    jev_threshold: float = 0.5
    jev_timeout: float = 3.0
    typesafe_api_key: str | None = None
    openrouter_api_key: str | None = None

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

    @property
    def wake_dir(self) -> Path:
        return self.state_dir / "wake"

    @property
    def models_wake_dir(self) -> Path:
        return self.repo_dir / "models" / "wake"

    @property
    def wake_features_dir(self) -> Path:
        return self.models_wake_dir / "features"

    @property
    def turn_dir(self) -> Path:
        return self.state_dir / "turn"

    @property
    def models_turn_dir(self) -> Path:
        return self.repo_dir / "models" / "turn"

    @property
    def state_json_path(self) -> Path:
        return self.state_dir / "state.json"

    @classmethod
    def from_env(
        cls,
        repo_dir: Path | None = None,
        *,
        config_path: Path | None = None,
        agent_cmd: str | None = None,
        mock_agent: bool = False,
        barge_in: bool | None = None,
        confirm_destructive: bool | None = None,
        wake_active: str | None = None,
    ) -> Settings:
        """Build Settings with precedence: CLI kwargs > PUDGY_* env > pudgy.toml > defaults."""
        root = (repo_dir or Path(__file__).resolve().parent.parent).resolve()
        state_dir = root / "state" / "voice"
        workspace_dir = Path("~/.openclaw/workspace").expanduser()
        toml = _load_toml_overrides(config_path or (root / "pudgy.toml"))

        def pick(key: str, env_name: str, default: object) -> object:
            env_val = os.environ.get(env_name)
            if env_val is not None and env_val != "":
                return env_val
            if key in toml:
                return toml[key]
            return default

        raw_mode = str(pick("level_mode", "PUDGY_LEVEL_MODE", "peak")).strip().lower()
        level_mode: LevelMode = "rms" if raw_mode == "rms" else "peak"

        raw_vad = pick("vad_model_path", "PUDGY_VAD_MODEL", None)
        vad_path = Path(str(raw_vad)).expanduser() if raw_vad else None

        raw_wake_onnx = pick("wake_onnx_path", "PUDGY_WAKE_ONNX", None)
        wake_onnx = Path(str(raw_wake_onnx)).expanduser() if raw_wake_onnx else None

        raw_turn_model = pick("turn_model_path", "PUDGY_TURN_MODEL", None)
        turn_model = Path(str(raw_turn_model)).expanduser() if raw_turn_model else None

        raw_jev_model = pick("jev_model", "PUDGY_JEV_MODEL", None)
        jev_model = str(raw_jev_model).strip() or None if raw_jev_model else None

        raw_jev_url = pick("jev_url", "PUDGY_JEV_URL", None)
        jev_url = str(raw_jev_url).strip() or None if raw_jev_url else None

        typesafe_api_key = (os.environ.get("TYPESAFE_API_KEY") or "").strip() or None
        openrouter_api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip() or None

        raw_wake_active = (
            wake_active
            if wake_active is not None
            else pick("wake_active", "PUDGY_WAKE_ACTIVE", None)
        )
        eff_wake_active = str(raw_wake_active).strip() if raw_wake_active else None
        if eff_wake_active == "":
            eff_wake_active = None

        raw_translate = pick("translate_cmd", "PUDGY_TRANSLATE_CMD", None)
        translate_cmd = str(raw_translate) if raw_translate else None

        eff_barge_in = (
            barge_in
            if barge_in is not None
            else _as_bool(pick("barge_in", "PUDGY_BARGE_IN", False), False)
        )
        eff_confirm = (
            confirm_destructive
            if confirm_destructive is not None
            else _as_bool(
                pick("confirm_destructive", "PUDGY_CONFIRM_DESTRUCTIVE", True),
                True,
            )
        )

        return cls(
            repo_dir=root,
            state_dir=state_dir,
            workspace_dir=workspace_dir,
            log_path=state_dir / "listen.log",
            piper_model_path=state_dir / "piper" / "en_US-ryan-medium.onnx",
            notify_script_path=workspace_dir / "scripts" / "telegram_send.py",
            card=str(pick("card", "PUDGY_CARD", "hw:1,0")),
            card_match=str(pick("card_match", "PUDGY_CARD_MATCH", "EMEET")),
            silence_rms=_as_float(pick("silence_rms", "PUDGY_SILENCE_RMS", 0.012), 0.012),
            level_mode=level_mode,
            min_voice_chunks=max(
                1,
                _as_int(pick("min_voice_chunks", "PUDGY_MIN_VOICE_CHUNKS", 1), 1),
            ),
            vad_enabled=_as_bool(pick("vad_enabled", "PUDGY_VAD_ENABLED", True), True),
            vad_threshold=_as_float(pick("vad_threshold", "PUDGY_VAD_THRESHOLD", 0.5), 0.5),
            vad_model_path=vad_path,
            wake_onnx_path=wake_onnx,
            wake_active=eff_wake_active,
            wake_threshold=_as_float(pick("wake_threshold", "PUDGY_WAKE_THRESHOLD", 0.8), 0.8),
            chime_volume=_as_float(pick("chime_volume", "PUDGY_CHIME_VOLUME", 0.6), 0.6),
            audio_keepalive=_as_bool(pick("audio_keepalive", "PUDGY_AUDIO_KEEPALIVE", True), True),
            keepalive_dither=max(
                0,
                min(64, _as_int(pick("keepalive_dither", "PUDGY_KEEPALIVE_DITHER", 1), 1)),
            ),
            wake_model_name=str(pick("wake_model_name", "PUDGY_WAKE_MODEL", "tiny.en")),
            cmd_model_name=str(pick("cmd_model_name", "PUDGY_CMD_MODEL", "base.en")),
            cmd_beam_size=max(1, _as_int(pick("cmd_beam_size", "PUDGY_CMD_BEAM_SIZE", 1), 1)),
            cmd_vad_filter=_as_bool(
                pick("cmd_vad_filter", "PUDGY_CMD_VAD_FILTER", False),
                False,
            ),
            piper_warm=_as_bool(pick("piper_warm", "PUDGY_PIPER_WARM", True), True),
            ack_overlap_stt=_as_bool(
                pick("ack_overlap_stt", "PUDGY_ACK_OVERLAP_STT", True),
                True,
            ),
            turn_enabled=_as_bool(pick("turn_enabled", "PUDGY_TURN_ENABLED", True), True),
            turn_threshold=_as_float(pick("turn_threshold", "PUDGY_TURN_THRESHOLD", 0.5), 0.5),
            turn_pause_check=_as_float(
                pick("turn_pause_check", "PUDGY_TURN_PAUSE_CHECK", 0.55),
                0.55,
            ),
            turn_model_path=turn_model,
            cmd_end_silence=_as_float(
                pick("cmd_end_silence", "PUDGY_CMD_END_SILENCE", 1.2),
                1.2,
            ),
            followup_window=_as_float(
                pick("followup_window", "PUDGY_FOLLOWUP_WINDOW", 4.0),
                4.0,
            ),
            barge_in=eff_barge_in,
            confirm_destructive=eff_confirm,
            translate_cmd=translate_cmd,
            agent_key=str(pick("agent_key", "PUDGY_AGENT_SESSION", "agent:main:voice")),
            agent_cmd_template=agent_cmd
            or str(pick("agent_cmd_template", "PUDGY_AGENT_CMD", DEFAULT_AGENT_CMD)),
            mock_agent=bool(mock_agent),
            jev_enabled=_as_bool(pick("jev_enabled", "PUDGY_JEV_ENABLED", True), True),
            jev_model=jev_model,
            jev_url=jev_url,
            jev_threshold=_as_float(pick("jev_threshold", "PUDGY_JEV_THRESHOLD", 0.5), 0.5),
            jev_timeout=max(0.2, _as_float(pick("jev_timeout", "PUDGY_JEV_TIMEOUT", 3.0), 3.0)),
            typesafe_api_key=typesafe_api_key,
            openrouter_api_key=openrouter_api_key,
        )
