# Developing Pudgy on macOS (and Offline Dev Workflow)

The production server runs `pudgy_voice.py run` under systemd with Linux ALSA.
This guide covers the local laptop workflow: same `pudgy/` loop, chimes, Silero
VAD, instant ONNX wake (`models/wake/` + `models.json`), and tests, using macOS
AVFoundation (`ffmpeg`) + `afplay`.

## 1. What to install

```bash
brew install ffmpeg          # microphone capture (avfoundation)
# brew install piper-tts     # optional on macOS: /usr/bin/say acts as fallback if missing
```

Create a virtualenv and install the package + dev tools:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" onnxruntime
```

*(What's already included without extra steps:)*
- **Smart Voice Filter (Silero VAD) & Smart Turn v3.2:** Silero VAD is bundled inside `faster-whisper`; Smart Turn v3.2 prosody endpointing (`smart-turn-v3.2-cpu.onnx`) is tracked under [models/turn/](../models/turn), and both are on by default.
- **Instant Wake (`models/wake/models.json`):** all `.onnx` classifiers live in [models/wake/](../models/wake) alongside [models/wake/models.json](../models/wake/models.json) (which maps each model to its valid wake words and runs `pudgy_hey_okay.onnx` + `pudgy_hello.onnx` in parallel by default for *"hey pudgy"*, *"okay pudgy"*, *"hello pudgy"*). Switch models via `--wake-model <name>`, `PUDGY_WAKE_ACTIVE`, or `wake_active` in `pudgy.toml` (displayed live in `make dev` / `make dev-mock`). Shared feature extractors live in [models/wake/features/](../models/wake/features).
- **Chimes & keepalive:** `up`, `down`, and `ack` auto-render locally into `state/voice/chime-*.wav` via `ffmpeg`; `audio_keepalive = true` keeps USB speakerphones (EMEET M1A) warm so chimes/TTS don't fade in at the start.
- **Piper voice (optional on Mac):** if `state/voice/piper/en_US-ryan-medium.onnx` + `piper` aren't installed locally, Pudgy automatically falls back to macOS `/usr/bin/say` (interruptible when `--barge-in` or `q` is used). `faster-whisper` downloads `tiny.en` and `base.en` once on first run (`~/.cache/huggingface`).
- **Jev follow-up detection (`pudgy/jev.py`):** optional zero-latency upgrade when `TYPESAFE_API_KEY` or `OPENROUTER_API_KEY` is exported (checked alongside TTS; automatically falls back to local `needs_followup()` rules offline or with `--mock-agent`).
- **`nest_say.py`:** optional OpenClaw workspace helper; missing it simply logs one `translate skipped:` line and proceeds cleanly in English.

## 2. Preflight check & microphone selection

Run diagnostics first:

```bash
make doctor
```

Pick or inspect your audio device:

```bash
python3 pudgy_voice.py --device list        # avfoundation table (macOS) or aplay -l (Linux)
python3 pudgy_voice.py --device ":1" --mock-agent
python3 pudgy_voice.py --backend linux --device auto doctor
```

- On macOS, `--device` uses the AVFoundation spec (`:default`, `:0`, `:1`, etc.).
- On Linux, `--device` sets the ALSA card (`hw:1,0`, `auto`, etc.).

## 3. Iterate locally (`make dev-mock` / `make dev`)

```bash
make dev-mock                 # stops any prior loop, then starts offline dashboard
make dev-mock ARGS="--barge-in"
make dev                      # stops any prior loop, then starts live dashboard
make observe                  # attach read-only dashboard to running headless service (SSH)
python3 pudgy_voice.py --headless --mock-agent
```

Common flags work either before or after a subcommand:

- Bare `pudgy_voice.py` launches the dashboard: live meter (`|` marks `silence_rms`), phase dwell timer, transcript/reply/error, turn timing bars, and scrolling log tail.
- Keys: `q` quit (stops loop, kills mic process group, restores terminal), `l` toggle key events filter, `d` dump state JSON to `state/voice/listen.log`, `r` reset meter peak, `?` help overlay.
- `--mock-agent` replies with a fixed English sentence without touching the OpenClaw gateway.
- `--barge-in` enables voice interruption (`"stop"`, `"cancel"`, or `"hey pudgy <command>"`) during TTS playback.
- `--agent-cmd "mycli ask --session {session} --message {message}"` swaps the agent binary cleanly (`shlex`-split).

You can also tune settings without editing code via a repo-root `pudgy.toml` (or `PUDGY_*` env vars):

```toml
wake_threshold = 0.8    # lower = more sensitive, higher = fewer false alarms
vad_enabled = true      # Silero human-voice filter
barge_in = true
```

## 4. Tests & quality gates

```bash
make check           # ruff lint + mypy --strict (0 type:ignore) + 251 hermetic pytest tests
make stats           # inspect listen.log(.1) wake hit rate & latencies
```

All tests are hermetic (no mic, speakers, or network needed). Backend tests pin
the Linux `sg audio -c ...` ALSA argv byte-for-byte so macOS refactors cannot
silently break `amon-server`.

## 5. Gotchas

- Never run two voice loops simultaneously against the same mic.
- `--headless` / `run` must never import `pudgy.ui` or `curses` (enforced in tests).
- If the dev dashboard meter stays flat below `|` (`silence_rms` = −38.4 dBFS), check macOS **System Settings → Privacy & Security → Microphone** permissions for your terminal app.
