# Pudgy Speaker — local voice loop for the EMEET OfficeCore M1A

Always-on, local-first voice loop. Say **"Hey Pudgy"**, **"Okay Pudgy"**, or
**"Hello Pudgy"**,
hear a quick ascending chime, ask your question, and Pudgy answers out loud
through the same speakerphone. Only the `openclaw agent` call (and optional
DeepSeek fallback TTS / translation) leaves the machine; VAD, wake spotting,
speech-to-text transcription, and Piper TTS all run locally.

```text
mic (always on) ──► MicBuffer thread (rolling 45 s buffer, absolute byte offsets)
                     │
                     ├─ instant ONNX wake (`models/wake/*.onnx` via `models.json`, pure onnxruntime)
                     │      └─ hit ⇒ 0.62 s `up` chime ⇒ command capture
                     │
                     └─ fallback Whisper wake (`tiny.en`, Silero VAD + loudness gate)
                            └─ same-breath cmd ⇒ skip `up` chime, re-decode (`base.en`)
                            └─ wake-only       ⇒ `up` chime ⇒ capture (`base.en` + VAD)

command ─► destructive? ⇒ spoken confirmation ─► ack chime ∥ `openclaw agent`
                                                        │
                                                        ▼
                                            pipelined Piper TTS (+ --barge-in)
                                                        │
                                                        ▼
                                            needs_followup()? ⇒ 4 s window (`up`)
```

---

## Hardware & Audio Backends

| Piece | Linux (server) | macOS (dev) |
|---|---|---|
| Device | EMEET OfficeCore M1A speakerphone | System default or `--device :N` |
| Capture / Play | `sg audio -c "arecord ..."` / `aplay` / `ffmpeg` | `ffmpeg -f avfoundation` / `afplay` |
| Default target | `hw:1,0` (`PUDGY_CARD=auto` auto-detects `EMEET`) | `:default` |
| Sample format | 16 kHz mono s16le in, 48 kHz stereo out | 16 kHz mono s16le in, native out |

To find audio devices on either platform:

```bash
python3 pudgy_voice.py --device list        # runs `aplay -l` (Linux) or `avfoundation` (macOS)
```

Every Linux ALSA call is wrapped in `sg audio -c ...` so the systemd user unit
[deploy/pudgy-voice.service](deploy/pudgy-voice.service) needs no `Group=audio`
override. To override the card without editing code, pass `--device hw:2,0`, set
`PUDGY_CARD=auto` in the environment, or put `card = "auto"` in `pudgy.toml`.

All platform audio logic lives in [pudgy/backends.py](pudgy/backends.py).
Subprocesses start in isolated sessions (`start_new_session=True`) and are torn
down via process-group signaling on shutdown or barge-in.

---

## Running & CLI Reference

Installed on `amon-server` as `~/.config/systemd/user/pudgy-voice.service`
(`Restart=always`, `RestartSec=3`, enabled at `default.target`).

### Make targets

```bash
make help        # list all Make targets
make doctor      # preflight checks (Python, packages, audio, VAD, wake ONNX, TTS, chimes)
make stats       # summarize listen.log(.1) wake hit rate, latencies, and top rejections
make check-api-key # verify TYPESAFE_API_KEY or OPENROUTER_API_KEY is configured for systemd
make run         # verify Jev API key in systemd, stop prior loops/unit, and restart headless unit
make status      # systemd unit status + live process count
make stop        # stop the systemd unit and any running pudgy loop process
make logs        # tail state/voice/listen.log
make observe     # attach read-only live dashboard to running daemon (great over SSH)
make dev         # stop prior loops and launch interactive dashboard (ARGS="--barge-in")
make dev-mock    # stop prior loops and launch offline dashboard (--mock-agent)
make chime       # delete, re-render, and play all cached chimes (down, up, ack)
make test        # hermetic pytest suite (no mic or audio hardware needed)
make check       # ruff lint + mypy --strict + pytest
make install     # copy deploy/pudgy-voice.service and daemon-reload
```

### CLI commands & flags

Common flags may be placed **before or after** any subcommand:

```bash
python3 pudgy_voice.py --help                 # full CLI help & examples
python3 pudgy_voice.py                        # interactive dev dashboard (no curses in `run`/`--headless`)
python3 pudgy_voice.py --mock-agent           # offline dev dashboard with canned replies
python3 pudgy_voice.py --headless             # plain stdout/log loop (= `run`)
python3 pudgy_voice.py observe                # read-only live dashboard attached to running daemon
python3 pudgy_voice.py run                    # systemd entrypoint (never imports pudgy.ui or curses)
python3 pudgy_voice.py run --once --seconds 30
python3 pudgy_voice.py --barge-in run         # allow spoken "stop"/"hey pudgy" to interrupt TTS
python3 pudgy_voice.py --no-confirm-destructive run
python3 pudgy_voice.py --backend darwin --device :1 --mock-agent
python3 pudgy_voice.py --backend linux --device auto doctor
python3 pudgy_voice.py record --seconds 4     # capture 4s -> state/voice/cmd.wav + print transcript
python3 pudgy_voice.py say "hello there"      # speak text through TTS pipeline
python3 pudgy_voice.py chime                  # refresh & play down, up, ack chimes
python3 pudgy_voice.py doctor                 # environment & asset preflight report
python3 pudgy_voice.py stats --days 7         # metrics for the last 7 days
```

### Interactive dev dashboard (`pudgy/ui.py`)

Bare `pudgy_voice.py` (`make dev` / `make dev-mock`) runs the loop on a
background thread and renders a curses (or ANSI `cbreak` fallback) dashboard:
live mic meter vs `silence_rms`, phase timer, last transcript/reply/error,
turn timing bars, and scrolling log tail. Keys: `q` quit (releases mic cleanly),
`l` toggle key-events filter, `d` dump state JSON to `listen.log`, `r` reset
meter peak, `?` help overlay.

To monitor a running headless daemon (`make run` / systemd / started by OpenClaw)
from an SSH session without touching the mic or stopping the service, run:

```bash
make observe      # same live dashboard UI, read-only; press `q` to detach
```

MacBook setup and laptop workflow: **[docs/DEV.md](docs/DEV.md)**.

---

## Architecture Notes

- **MicBuffer thread ([pudgy/audio.py](pudgy/audio.py)).** Continuously drains
  capture stdout in `chunk_bytes` (4000 B = 125 ms) frames into a rolling 45 s
  deque keyed by absolute byte offset (`mark()`, `next_chunks()`, `blob()`), so
  Whisper decoding, chimes, and TTS never drop incoming microphone audio.
- **Smart Voice Filter / Silero VAD ([pudgy/audio.py](pudgy/audio.py)).** Enabled
  by default (`vad_enabled=True`) using the `silero_vad_v6.onnx` model bundled
  inside `faster-whisper` (and supporting custom v4/v5/v6 models via
  `vad_model_path`). Requires **both** room loudness (`level > silence_rms`)
  **and** Silero human-speech classification across wake segmentation and
  command/follow-up capture, filtering out fans, dishes, bumps, and distant
  low-level background chatter. Falls back to the loudness gate with a logged
  warning if ONNX fails.
- **Instant Wake (`openWakeWord` pure ONNX, [pudgy/wake.py](pudgy/wake.py)).**
  All custom `.onnx` wake classifiers live together in
  [models/wake/](models/wake) and are registered with their supported wake words
  in [models/wake/models.json](models/wake/models.json) (provenance in
  [models/wake/source.txt](models/wake/source.txt)). Which model is active comes
  from config (`--wake-model` / `PUDGY_WAKE_ACTIVE` / `pudgy.toml` `wake_active` /
  `models.json` `"active"`, currently `["pudgy_hey_okay.onnx", "pudgy_hello.onnx"]`
  in parallel for *"hey pudgy"* / *"okay pudgy"* / *"hello pudgy"*). Audio streams in 80 ms frames
  through bundled Apache-2.0 feature extractors in
  [models/wake/features/](models/wake/features) using `onnxruntime` + `numpy`
  with **zero extra pip packages** needed. On hit, it chimes immediately without
  transcribing room/TV chatter. When no custom `.onnx` models are present,
  Pudgy seamlessly falls back to Whisper `tiny.en` + `is_wake()`.
- **Chimes ([pudgy/chime.py](pudgy/chime.py)).** Rendered once via `ffmpeg` as
  48 kHz stereo PCM wavs in `state/voice/` with `.version` sidecars (`chime_ver
  = "v6-single-up"`):

  | Chime | Sound | Meaning |
  |---|---|---|
  | `up` | Single 0.62 s ascending (1046 → 1568 Hz) | Wake confirmed, and each follow-up window opening |
  | `down` | Single 0.62 s descending (1568 → 1046 Hz) | Listening window closed with no speech / cancelled |
  | `ack` | 1.00 s double-pip (1046 Hz × 2) | Overlaps concurrently with `openclaw agent` (`ask_with_ack`) |
- **Zero Fade-In Playback Keepalive ([pudgy/backends.py](pudgy/backends.py)).**
  Enabled by default (`audio_keepalive=True`) so USB conference speakerphones
  (such as the EMEET OfficeCore M1A) do not put their internal speaker amp to
  sleep and fade-in/clip the start of chimes or TTS. On Linux ALSA it holds a
  single low-latency `aplay` stream open with inaudible `±keepalive_dither` LSB
  noise (`~ −90 dBFS`) and splices chimes/TTS directly into it; on macOS it keeps
  a lightweight `afplay` keepalive stream active in the background.

- **Command Capture, Smart Turn v3 Prosody & Follow-Up Chain ([pudgy/capture.py](pudgy/capture.py), [pudgy/turn.py](pudgy/turn.py), [pudgy/text.py](pudgy/text.py)).**
  Uses two layers to tell a thinking pause from the end of your question:
  1. **Audio intonation (Smart Turn v3.2):** after `turn_pause_check` (`0.55 s`)
     of pause, [models/turn/smart-turn-v3.2-cpu.onnx](models/turn/smart-turn-v3.2-cpu.onnx)
     evaluates your last 8 s of audio (`0..1` turn-complete score); mid-thought
     intonation holds the mic open up to `cmd_end_silence_max` (`2.8 s`) without
     an early Whisper pass, while completed turns close faster.
  2. **Filler & multi-pause text guard:** `needs_more_speech()` catches dangling
     clauses, trailing `...`, filler words (*"um"*, *"uh"*, *"hmm"*), and
     hesitation phrases (*"hold on"*, *"let's see"*, *"you know"*), resets the
     extension budget whenever you resume speaking, and cancels filler-only noise
     (`is_filler_only()`). Empty wake captures give up at `cmd_empty_max` = 2.0 s.
  Replies are evaluated for follow-up either by **TypeSafe AI Jev** (`Noul` yes/no
  model over `TYPESAFE_API_KEY` or `OPENROUTER_API_KEY`, running concurrently
  with TTS playback for zero added latency) or automatically by the local
  `needs_followup()` fallback (opening a 4 s `up` window only for questions /
  active prompts, never passive sign-offs like *"Just say the word when you need
  something"*).
- **Pipelined TTS, Safety, & Barge-In ([pudgy/tts.py](pudgy/tts.py), [pudgy/safety.py](pudgy/safety.py), [pudgy/loop.py](pudgy/loop.py)).**
  - Multi-sentence English replies render sentence `i+1` with Piper concurrently
    while playing sentence `i` cleanly interruptibly. Fallback chain: Piper →
    `nest_say` (if present in `~/.openclaw/workspace/scripts`) → macOS
    `/usr/bin/say`.
  - Destructive/external requests (`delete`, `remove`, `send email/text`,
    `transfer`, `shut down`, `reboot`, etc.) require explicit non-negated spoken
    confirmation (`--no-confirm-destructive` disables).
  - With `--barge-in` (`barge_in = true`), speaking `"stop"` / `"cancel"` /
    `"hey pudgy ..."` interrupts playback; a bare stop skips follow-up, while
    `"hey pudgy <command>"` chains straight into the next turn.
- **Heard-but-not-woken Notifier ([pudgy/notify.py](pudgy/notify.py)).** Active
  in Whisper-wake fallback mode: alerts Telegram via `telegram_send.py`
  (rate-limited & deduplicated) when directed speech ≥ 2.5 s misses the wake word.

---

## Configuration (`pudgy/config.py`, `pudgy.toml`, `PUDGY_*`)

Precedence: **CLI flags > `PUDGY_*` env vars (non-empty) > optional repo-root `pudgy.toml` > defaults**.

| Setting (`Settings` / `pudgy.toml`) | Env var | Default | Meaning |
|---|---|---|---|
| `card` | `PUDGY_CARD` | `"hw:1,0"` | Linux ALSA card (`"auto"` resolves `card_match`) |
| `card_match` | `PUDGY_CARD_MATCH` | `"EMEET"` | Substring matched in `aplay -l` when `card = "auto"` |
| `silence_rms` | `PUDGY_SILENCE_RMS` | `0.012` | Room loudness gate (~ −38.4 dBFS) |
| `level_mode` | `PUDGY_LEVEL_MODE` | `"peak"` | Amplitude meter mode: `"peak"` or `"rms"` |
| `min_voice_chunks` | `PUDGY_MIN_VOICE_CHUNKS` | `1` | Consecutive voiced 125 ms frames required to open segment |
| `vad_enabled` | `PUDGY_VAD_ENABLED` | `true` | Enable Silero VAD human-speech gating |
| `vad_threshold` | `PUDGY_VAD_THRESHOLD` | `0.5` | Silero VAD speech probability cutoff (`0..1`) |
| `vad_model_path` | `PUDGY_VAD_MODEL` | unset | Custom Silero ONNX path (auto-discovers bundled model when unset) |
| `wake_onnx_path` | `PUDGY_WAKE_ONNX` | unset | Custom wake `.onnx` file or dir (overrides `models.json` active lookup) |
| `wake_active` | `PUDGY_WAKE_ACTIVE` | unset | Active ONNX model filename/stem from `models/wake/models.json` (or `"all"`; overridden by `--wake-model`) |
| `wake_threshold` | `PUDGY_WAKE_THRESHOLD` | `0.8` | ONNX wake classifier threshold (raise for fewer false triggers, lower for more range) |
| `chime_volume` | `PUDGY_CHIME_VOLUME` | `0.6` | Chime playback volume (−4.5 dB) |
| `audio_keepalive` | `PUDGY_AUDIO_KEEPALIVE` | `true` | Keep speaker stream warm continuously to prevent amp wake fade-in |
| `keepalive_dither` | `PUDGY_KEEPALIVE_DITHER` | `1` | 16-bit PCM keepalive dither LSBs (`0` = zeros, `1` ≈ −90 dBFS, clamped `0..64`) |
| `wake_model_name` | `PUDGY_WAKE_MODEL` | `"tiny.en"` | Whisper model for fallback wake pass (`fast=True`) |
| `cmd_model_name` | `PUDGY_CMD_MODEL` | `"base.en"` | Whisper model for command & follow-up transcription |
| `cmd_beam_size` | `PUDGY_CMD_BEAM_SIZE` | `1` | Beam size for command Whisper decode (`1` = fastest greedy decode) |
| `cmd_vad_filter` | `PUDGY_CMD_VAD_FILTER` | `false` | Secondary Whisper VAD pass (disabled by default since Silero already gates capture) |
| `piper_warm` | `PUDGY_PIPER_WARM` | `true` | Keep a persistent `piper --json-input` process warm in RAM across turns |
| `ack_overlap_stt` | `PUDGY_ACK_OVERLAP_STT` | `true` | Play the short `ack` chime concurrently with Whisper STT decode |
| `cmd_end_silence` | `PUDGY_CMD_END_SILENCE` | `1.2` | Trailing silence (s) before command decode |
| `turn_enabled` | `PUDGY_TURN_ENABLED` | `true` | Enable Smart Turn v3.2 audio prosody/intonation endpointing |
| `turn_threshold` | `PUDGY_TURN_THRESHOLD` | `0.5` | Smart Turn turn-complete cutoff (`0..1`) |
| `turn_pause_check` | `PUDGY_TURN_PAUSE_CHECK` | `0.55` | Pause duration (s) before running Smart Turn check |
| `turn_model_path` | `PUDGY_TURN_MODEL` | unset | Custom Smart Turn `.onnx` path (auto-loads `state/voice/turn/` & `models/turn/`) |
| `followup_window` | `PUDGY_FOLLOWUP_WINDOW` | `4.0` | Seconds to begin speaking in a follow-up window |
| `barge_in` | `PUDGY_BARGE_IN` | `false` | Allow interrupting TTS playback with voice stop/wake |
| `confirm_destructive` | `PUDGY_CONFIRM_DESTRUCTIVE` | `true` | Require spoken confirmation before destructive commands |
| `translate_cmd` | `PUDGY_TRANSLATE_CMD` | unset | External translation CLI template (supports `{text}`) |
| `agent_key` | `PUDGY_AGENT_SESSION` | `"agent:main:voice"` | OpenClaw session key (`{session}`) |
| `agent_cmd_template` | `PUDGY_AGENT_CMD` | `openclaw agent --session-key {session} --message {message} --json` | Agent command template |
| `jev_enabled` | `PUDGY_JEV_ENABLED` | `true` | Use TypeSafe Jev for `needs_followup` when an API key is exported |
| `jev_model` | `PUDGY_JEV_MODEL` | unset | Jev model override (default: `jev-latest` or `typesafe/jev-latest`) |
| `jev_threshold` | `PUDGY_JEV_THRESHOLD` | `0.5` | Jev `noul` probability cutoff (`0..1`) for opening a follow-up window |
| `typesafe_api_key` / `openrouter_api_key` | `TYPESAFE_API_KEY` / `OPENROUTER_API_KEY` | unset | Optional env-only API key (native TypeSafe or OpenRouter) for Jev |

---

## Agent & OpenClaw Usage Guide

For coding agents, OpenClaw skills, or automated diagnostics working with this repo:

### Repository layout

- [pudgy_voice.py](pudgy_voice.py) — thin root entrypoint kept stable for `deploy/pudgy-voice.service`.
- [pudgy/](pudgy) — typed Python 3.10+ package (`config`, `logging`, `state`, `backends`, `audio`, `wake`, `text`, `chime`, `transcribe`, `tts`, `agent`, `capture`, `notify`, `loop`, `ui`, `cli`, `doctor`, `stats`).
- [models/wake/](models/wake) — tracked `openWakeWord` `.onnx` wake classifiers, `models.json` registry (model -> wake words + active selector), and shared `features/` extractors.
- [models/turn/](models/turn) — tracked Pipecat `smart-turn-v3.2-cpu.onnx` end-of-turn prosody classifier (BSD-2-Clause).
- [tests/](tests) — 251 hermetic unit tests (zero mic/audio/network hardware required).
- `state/voice/` (gitignored) — runtime `listen.log` (rotates at 5 MB to `listen.log.1`), cached chimes, Piper ONNX voice, `accepts/` (last 20 wake clips), `cmd.wav`.

### OpenClaw bridge contract ([pudgy/agent.py](pudgy/agent.py))

1. **Prompt wrapper:** Every user command is sent with the voice constraint suffix:
   ```text
   <spoken transcript>

   [source: voice; voice device: reply in ENGLISH only, plain text, max 2 short sentences, no markdown, no emoji, this is read aloud by TTS]
   ```
2. **Expected stdout JSON:**
   ```json
   {"result": {"meta": {"finalAssistantVisibleText": "Plain spoken reply."}}}
   ```
   Non-zero exit codes, timeouts, or non-JSON stdout are logged and replaced safely with `"Sorry, something went wrong."` / `"Sorry, that took too long."` so tracebacks are never read aloud.
3. **Diagnostic & verification commands:**
   - Health check before blaming hardware: `python3 pudgy_voice.py doctor`
   - Latency & wake hit summary: `python3 pudgy_voice.py stats --days 7`
   - Quality gate after any code change: `make check` (`ruff`, `mypy --strict` with zero `# type: ignore`, `pytest`).
   - Hard invariants: Python 3.10+ syntax only; `run` / `--headless` must never import `pudgy.ui` or `curses`; never run two loops against the same mic simultaneously.

---

## Dependencies

- **Python packages:** `faster-whisper`, `numpy`, `onnxruntime` (dev/CI extras in `pyproject.toml`: `mypy`, `pytest`, `pytest-cov`, `ruff`).
- **System binaries:** Linux uses `arecord`, `aplay`, `sg` (`util-linux`), `ffmpeg`, `piper`, `openclaw`; macOS dev uses `ffmpeg`, `afplay`, `/usr/bin/say` fallback (plus optional `piper-tts`).
- **Optional external workspace hook (`~/.openclaw/workspace/scripts/nest_say.py`):** used when present for Tagalog detection/translation and DeepSeek MP3 fallback if Piper is unavailable; otherwise skipped cleanly without failing English playback (override translation cleanly via `PUDGY_TRANSLATE_CMD`).
