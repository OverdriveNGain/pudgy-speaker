# Pudgy Speaker — local voice loop for the EMEET OfficeCore M1A

Always-on, mostly-local voice loop. Say **"hey pudgy"** (or "okay pudgy"),
hear a chime, ask your question, and Pudgy answers out loud through the same
speakerphone. Only the agent reply and the optional DeepSeek TTS leave the
machine; wake detection, command transcription and normal TTS are local.

```
mic (always on) ──► MicBuffer thread (rolling 45 s buffer, absolute offsets)
                     │
                     ├─ level gate → speech segment cut on 0.35 s silence
                     │      └─ whisper base.en (greedy, fast) → is_wake()
                     │              └─ hit ⇒ ascending chime + command capture
                     └─ command → ack chime ∥ `openclaw agent` → reply → piper TTS
                                     └─ needs_followup()? ⇒ 4 s window
```

## Hardware

| Piece | Value |
|---|---|
| Device | EMEET OfficeCore M1A speakerphone |
| ALSA PCM | `hw:1,0` (`CARD` in the script) |
| Format | 16 kHz mono s16le in, 48 kHz stereo out |

The card index can move between boots. If nothing plays or nothing is heard:

```
sg audio -c "aplay -l"     # find the M1A's card number
sg audio -c "arecord -l"
```

and update `CARD`.

Every ALSA call is wrapped in `sg audio -c ...` because the gateway/agent
process may predate `jeremy` being added to the `audio` group. The systemd user
unit therefore needs **no** `Group=audio` hack — `sg` supplies the group.

## Running

Installed as a systemd user unit (`~/.config/systemd/user/pudgy-voice.service`),
`Restart=always`, `RestartSec=3`, enabled at `default.target` (lingering is on).

```
make status      # unit state + process count
make run         # restart the loop (server, through systemd)
make dev         # interactive dev dashboard, in the foreground
make dev-mock    # interactive dev dashboard with canned agent replies (offline)
make logs        # tail state/voice/listen.log
make chime       # regenerate + play both chimes
make test        # hermetic unit tests (pytest)
make check       # lint (ruff) + strict typecheck (mypy) + pytest
make doctor      # preflight check (binaries, models, audio device)
make stats       # wake/latency/rejection summary from listen.log
make stop
systemctl --user restart pudgy-voice      # the raw form
journalctl --user -u pudgy-voice -f       # stdout/stderr (state/voice/run.out too)
```

The systemd unit runs `pudgy_voice.py run`, which is the plain (headless) loop
and behaves exactly as it always has. Everything below is for humans at a
keyboard.

### Dev mode (2026-12-03)

Bare `pudgy_voice.py` starts the loop on a background thread plus a terminal
dashboard: state machine, live mic level against `SILENCE_RMS`, transcripts,
per-turn timing bars, log tail, backend/uptime/turn count. Keys: `q` quit, `l`
log filter, `d` dump state, `r` reset meter, `?` help.

```
python3 pudgy_voice.py                      # dashboard (this platform's backend)
python3 pudgy_voice.py --headless           # plain loop, no UI (= `run`)
python3 pudgy_voice.py --mock-agent         # canned replies, no gateway
python3 pudgy_voice.py --backend darwin --device :1
python3 pudgy_voice.py --device list        # avfoundation / aplay -l table
```

`--headless` and `run` never import `pudgy.ui` or `curses`: the server path is
unchanged. macOS setup and the laptop workflow: **[docs/DEV.md](docs/DEV.md)**.

Manual foreground run (debugging, Ctrl-C to stop — stop the unit first, two
loops fight over the mic):

```
/usr/bin/python3 -u pudgy_voice.py run
/usr/bin/python3 pudgy_voice.py run --once --seconds 30
/usr/bin/python3 pudgy_voice.py record --seconds 4   # mic level + transcript
/usr/bin/python3 pudgy_voice.py say "hello there"    # TTS out only
```

Audio plumbing lives in `pudgy/backends.py` (`LinuxBackend` = `sg audio -c`
arecord/aplay/ffmpeg on `hw:1,0`; `DarwinBackend` = ffmpeg avfoundation capture
+ afplay). No ALSA literal survives outside that module.

## Architecture notes

**MicBuffer thread.** A daemon thread drains `arecord` continuously into a
rolling deque of `(absolute_offset, bytes)`. Everything else addresses audio by
absolute byte offset (`mark()`, `next_chunks()`, `blob()`), so the loop never
blocks the mic while whisper decodes, a chime plays, or TTS speaks. Speech that
arrives mid-transcription is still recoverable as the command (this was the
"command: speech=0.0s" bug class).

**Chimes.** Three tones, all 1046 Hz family, played at `CHIME_VOLUME` (0.6):
- `up` 1.3 s ascending (1046 then 1568 Hz) - wake confirmed
- `down` 0.58 s descending (1568 then 1046 Hz) - a listening window closed with nobody talking
- `ack` 1.0 s, first note of `up` twice with no pitch change - replaces the old spoken fillers
  ("Okay, hold on") before every reply, follow-up rounds included. Filler wavs were deleted 2026-12-02.
  Since 2026-12-02 the ack plays **concurrently** with the `openclaw agent` call
  (`ask_with_ack()`), so it costs no reply latency, and both are joined before any
  TTS starts - the ack is always heard first, and it never overlaps mic capture.

**Wake detection.** A speech segment ends after `SEG_END_SILENCE` of silence
(or 8 s max, or 3 s of trailing silence in the follow-up path). It is
transcribed with whisper `base.en`, greedy decode, **no VAD pass** (`fast=True`)
so the chime lands close behind the wake phrase. `is_wake()` needs a wake
prefix (`hey/hi/okay/yo/...`) *and* a fuzzy name match (`difflib` ratio ≥ 0.66
against "pudgy"/"pudge", or an explicit `WAKE_VERIFY` token) — far-field mics
hear "pudgy" as fudgy/budget/pudge. Accepted wake audio is saved to
`state/voice/accepts/` (last 20) for auditing.

**Chime semantics.**

| Tone | Recipe (`CHIME_VER`) | Meaning |
|---|---|---|
| ascending | 1046 Hz → 1568 Hz, echo pair | wake confirmed **and** every follow-up window opening |
| descending | 1568 Hz → 1046 Hz, ~0.6 s | the listening window closed with nobody talking — request cancelled |

Chime wavs are rendered once into `state/voice/chime-*.wav` with a
`.version` sidecar; bump `CHIME_VER` when a recipe changes and they regenerate
on next use. `make chime` deletes and re-renders both.

**Conversation chain.** After the reply, `needs_followup()` (question mark in
the last 120 chars, or one of `FOLLOWUP_PHRASES`) decides whether to open a
window: ascending chime, then up to `FOLLOWUP_WINDOW` seconds to start talking.
Empty window ⇒ descending chime, turn over. Chains are unlimited — each answer
that invites another turn reopens the window.

## Tunables (`pudgy_voice.py`, top of file)

| Constant | Default | What it does |
|---|---|---|
| `SILENCE_RMS` | `0.012` (~ −38 dBFS) | level gate for "this is speech" |
| `SEG_END_SILENCE` | `0.35` s | silence that ends a speech segment (was 0.55). Both silence constants are compared against a counter that grows in 0.125 s `CHUNK` steps, so the *effective* cut is the first multiple of 0.125 at or above the value: 0.35 and 0.30 both cut at 0.375 s, 0.25 cuts at 0.250 s |
| `CMD_END_SILENCE` | `1.2` s | silence that ends a captured command (was 2.0; the endpoint guard re-opens it) |
| `CMD_END_SILENCE_MAX` | `2.8` s | hard cap when the transcript dangles (`needs_more_speech`) — one re-decode, then accept |
| `FOLLOWUP_WINDOW` | `4.0` s | time to start a follow-up turn |
| `CHIME_VOLUME` | `0.6` (−4.5 dB) | chime playback volume |
| `WAKE_MODEL_NAME` | `tiny.en` | model used for the wake check (fast). Command transcripts stay on `base.en` |
| `CMD_MODEL_NAME` | `base.en` | model used for command transcription |
| `CHIME_VER` | `"v4-updown"` | bump to re-render cached chimes |
| `BUFFER_SECONDS` | `45.0` | rolling mic buffer length |
| `PREROLL_SECONDS` | `0.30` | audio kept before the level trigger fires |
| `WAKE_COOLDOWN` | `2.0` s | minimum gap between wakes |
| `CMD_MAX` | `12.0` s | hard cap on a command recording |
| `AGENT_KEY` | `agent:main:voice` | agent session (env `PUDGY_AGENT_SESSION`) |

### Configuration & Safety

Tunables in [pudgy/config.py](pudgy/config.py) can be overridden without editing code via an optional `pudgy.toml` at repo root or `PUDGY_*` environment variables (`PUDGY_CARD=auto`, `PUDGY_LEVEL_MODE=rms`, `PUDGY_MIN_VOICE_CHUNKS=2`, `PUDGY_VAD_ENABLED=true`, `PUDGY_VAD_THRESHOLD=0.5`, `PUDGY_BARGE_IN=true`, `PUDGY_CONFIRM_DESTRUCTIVE=true`, `PUDGY_TRANSLATE_CMD=...`, `PUDGY_VAD_MODEL=...`, `PUDGY_WAKE_ONNX=...`, `PUDGY_WAKE_THRESHOLD=0.35`).
Silero human-voice VAD (bundled inside `faster-whisper`) runs on by default alongside the `silence_rms` loudness gate; drop trained `openWakeWord` `.onnx` models (e.g. `hey_pudgy.onnx`, `okay_pudgy.onnx`) into `models/wake/` (commit to Git — zero extra pip installs needed!) or `state/voice/wake/` to enable instant wake detection.
Piper TTS pipelines multi-sentence replies so sentence 1 plays while sentence 2 renders, and destructive/external commands ask for spoken confirmation by default (`--no-confirm-destructive` disables).

## Troubleshooting

**No chime / chime silent**

```
ls -l state/voice/chime-*.wav state/voice/chime-*.wav.version
ffmpeg -hide_banner -i state/voice/chime-up.wav -af volumedetect -f null - 2>&1 | grep mean_volume
sg audio -c "aplay -l"        # is the M1A still hw:1,0?
make chime                    # force re-render + play
```

Chimes play through the **ffmpeg → alsa** path (`play(..., raw=False)`), not
`aplay`: the M1A would intermittently swallow aplay clips. Very short clips
also need `apad` to drain the buffer.

**Commands get lost / truncated**

Check `command: speech=...s peak=...dBFS` lines in `state/voice/listen.log`. A
`speech=0.0s` with a plausible peak means the buffer offsets drifted (MicBuffer
`mark()`/`next_chunks()` are the only source of truth — do not read the mic
inline anywhere). Low peak ⇒ wrong card or muted mic.

**Chime late**

Both whisper models are warmed at startup (`tiny.en` for the wake check, `base.en`
for commands — warming only the default used to leave the first wake paying a cold
`base.en` load). Whisper is int8 on CPU: `tiny.en` ≈0.3 s, `base.en` ≈0.65 s per
check when the box is idle. Long segments delay the chime —
`SEG_END_SILENCE` trades latency for completeness; it went 0.55 -> 0.35 on 2026-12-02 to shorten the wait before the wake chime.

**Per-turn timing line (2026-12-02)**

Every completed round writes one line to `state/voice/listen.log`:

```
timing: close=0.38 wake=0.31 chime=1.30 cmd=1.75 cmd_dec=0.62 ack=1.00 agent=2.40 overlap=1.00 tts=0.55 play=3.10
```

| Field | Meaning |
|---|---|
| `close` | silence waited after the last voiced chunk before the wake segment closed (≈ `SEG_END_SILENCE`) |
| `wake` | `tiny.en` decode of the wake segment |
| `chime` | ascending chime playback (wake confirmed) |
| `cmd` | command capture wall time, from the end of the chime to the gate closing (includes the trailing silence) |
| `cmd_dec` | `base.en` decode(s) inside that capture (2 decodes when the endpoint guard fires) |
| `ack` | ack chime playback |
| `agent` | `openclaw agent` call |
| `overlap` | the part of `ack`/`agent` that ran concurrently — the latency this bought |
| `tts` | piper render (sentence-by-sentence) up to the first audio |
| `play` | reply playback |

Gap 1 (wake phrase → chime) ≈ `close + wake`. Gap 2 (you stop talking → reply
audio) ≈ `cmd + max(ack, agent) + tts` — with `cmd` dominated by the trailing
silence inside `CMD_END_SILENCE` and `agent` varying by model.

**Follow-up window never opens / always opens**

`needs_followup()` is a pure text heuristic; `followup needed: True/False`
lines in the log are the ground truth. No extra model call is made.

**Unit fails to start**

```
journalctl --user -u pudgy-voice -n 50 --no-pager
tail -20 state/voice/run.out
```

Fallback that always worked manually (stop the unit first):

```
cd ~/.openclaw/workspace-pudgy-speaker
setsid nohup /usr/bin/python3 -u pudgy_voice.py run >> state/voice/run.out 2>&1 &
```

## External dependency (not in this repo)

`pudgy_voice.py` inserts `~/.openclaw/workspace/scripts` on `sys.path` and
imports **`nest_say`** for Tagalog detection/translation and the DeepSeek TTS
fallback (`nest_say.MEDIA_DIR`, `tts()`, `to_mp3()`, `normalize_for_tts()`).
That path must exist for non-English replies and for the fallback TTS; a
missing module is logged as `translate skipped: ...` and piper still handles
English. Python packages used: `vosk`, `faster_whisper`, `numpy`; binaries:
`arecord`, `aplay`, `sg`, `ffmpeg`, `piper`, `openclaw`.
