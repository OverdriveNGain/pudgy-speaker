# Developing the Pudgy voice loop on a MacBook (2026-12-03)

The server keeps running exactly as before (`pudgy_voice.py run` under systemd,
Linux ALSA). This page is the laptop workflow: same loop, same tests, same log,
but on macOS audio through AVFoundation.

## 1. What to install

```bash
brew install ffmpeg          # capture (avfoundation) + gain/TTS muxing
brew install piper-tts       # local TTS, or download a release into PATH
```

Python side (no new dependencies were added for the UI — curses is stdlib):

```bash
python3 -m pip install faster-whisper numpy
```

Models and runtime files live in `state/voice/` (gitignored) and are copied,
never re-downloaded, if you already have them on the server:

```
state/voice/piper/en_US-ryan-medium.onnx      # piper voice
state/voice/piper/en_US-ryan-medium.onnx.json
state/voice/chime-*.wav                       # rendered chimes (48k stereo)
```

`faster-whisper` downloads `tiny.en` and `base.en` on first use (cached in
`~/.cache/huggingface`). The chimes and TTS wavs are plain 48 kHz stereo
PCM wavs — the same files play fine through `afplay`, so nothing needs
re-rendering on the Mac (ffmpeg `lavfi` sine generation works there too).

`nest_say.py` (Tagalog translate + DeepSeek TTS fallback) is optional on a
dev box: a missing module is logged as `translate skipped: ...` and piper
still handles English.

## 2. Point it at the Mac microphone

```bash
python3 pudgy_voice.py --device list       # ffmpeg avfoundation device table
python3 pudgy_voice.py --device ":1"       # pick an input (":default" is the default)
```

`--device` is the avfoundation spec: `:N` for the Nth audio input, or
`NAME:N` for an exact name. If capture fails, ffmpeg usually says which index
it rejected — run `--device list` and use the number next to the mic.

The backend is chosen by platform; force it when in doubt:

```bash
python3 pudgy_voice.py --backend darwin
python3 pudgy_voice.py --backend linux      # on a Linux laptop, same as server
```

## 3. Iterate: dev dashboard and mock agent

```bash
python3 pudgy_voice.py --mock-agent         # no gateway needed
python3 pudgy_voice.py --headless           # plain loop, old log behaviour
```

Bare invocation = dashboard (state machine, mic level vs `SILENCE_RMS`,
transcripts, timing bars, log tail). Keys: `q` quit, `l` log filter, `d` dump
state, `r` reset meter, `?` help. `q` stops the loop, kills the capture process
and restores the terminal.

`--mock-agent` logs one loud line (`agent: MOCK MODE active ...`) and then
answers every turn with a fixed sentence, so the loop cost is piper TTS plus
playback only. To use a different agent command:

```bash
python3 pudgy_voice.py --agent-cmd "mycli ask --session {session} --message {message}"
```

`{session}` and `{message}` are substituted per call and the template is
split with `shlex`, so a message with spaces stays one argument.

## 4. Tests & checks

```bash
make test            # hermetic, no mic, no audio device
make check           # ruff + mypy --strict + pytest
```

The backend tests pin the Linux argv byte-for-byte (card path, `sg audio -c`,
rate), so a refactor that would change the server's device path fails on the
Mac before it can reach the unit.

## 5. gotchas

- Two loops must never run at once on one mic. Stop a local dev loop before
  restarting the server's unit (and vice versa).
- `--headless` never imports `pudgy.ui`/`curses`; a traceback that mentions them
  is a bug in the dev path, not the server path.
- The meter's `|` is the `SILENCE_RMS` gate (-38.4 dBFS). A Mac mic that never
  crosses it is a macOS microphone-permission or input-gain problem, not a loop
  bug (`System Settings > Privacy & Security > Microphone`).
