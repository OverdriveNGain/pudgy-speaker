# Notes / decisions

## 2026-12-02 — conversational follow-ups + chime semantics

- **Chime volume 0.6 (−4.5 dB).** The old chime was startlingly loud; Jeremy
  called it 20 % perceived quieter. Recipe unchanged, only `CHIME_VOLUME`.
  `CHIME_VER` bumped to `v4-updown` so cached wavs re-rendered.
- **Two chimes, two meanings.** Ascending (1046 → 1568 Hz, echo pair) = wake
  confirmed, and also opens every follow-up listening window. Descending
  (1568 → 1046 Hz, ~0.6 s) = the window closed with nobody talking, i.e. the
  request was cancelled. The descending tone deliberately does *not* mark the
  end of a captured command; the ack chime covers the old spoken filler role.
- **4 s follow-up window** (`FOLLOWUP_WINDOW`). After each reply the loop asks
  `needs_followup(reply)`; if true, chime up and listen up to 4 s for the next
  turn. Nothing said ⇒ chime down, turn ends.
- **`needs_followup()` heuristic, no extra model call.** True when the reply's
  last 120 chars contain `?`, or any of `FOLLOWUP_PHRASES` ("would you like",
  "should i", "what time", …). Closing statements like "Reminder set for
  noon." stay closed.
- **Unlimited conversational chains.** Each answer that invites another turn
  reopens the window; rounds are logged as `reply [2]`, `reply [3]`, … so a
  chain is visible in `listen.log`.
- **MicBuffer thread.** The mic is now drained continuously by a daemon thread
  into a rolling 45 s deque keyed by absolute byte offset. Wake checks, chime
  playback and TTS no longer block `arecord`, so speech spoken over the
  transcription gap is recovered as the command instead of being lost
  (`command: speech=0.0s`).
- **Wake check uses greedy whisper.** `whisper_text(..., fast=True)`:
  `beam_size=1`, no VAD pass, so the chime fires close behind the wake phrase
  instead of ~2 s later.

## 2026-12-02 — packaging

- Code moved out of `~/.openclaw/workspace/scripts/pudgy_voice.py` into this
  standalone repo. Runtime state moved from
  `~/.openclaw/workspace/state/voice/` to `<repo>/state/voice/` (models were
  moved, not re-downloaded).
- Runs as the systemd user unit `pudgy-voice.service` instead of a `setsid
  nohup` launch, so it survives crashes and reboots.
- `nest_say` still lives in the main OpenClaw workspace; that import is the one
  cross-repo dependency (see README).

## 2026-12-02 (later)
- `SEG_END_SILENCE` 0.55 -> 0.35 s to shorten the silence before the wake chime (Jeremy: 1b, 3a).
- Spoken fillers removed entirely; a new `ack` chime (1046 Hz twice, no pitch change, same 0.70 s
  spacing as the chime notes) plays before every reply, follow-up rounds included.
- Filler wav directory deleted. `CHIME_VER` bumped to v5-ack so cached tones re-render.

## 2026-12-02 cleanup pass
- Dropped the dead vosk path (MODEL/_recognizer; `record` now uses whisper), plus unused
  WAKE_WORDS, whisper_verify, FILLER_DIR, the CHIME alias, and the random import.
- One shared `looks_like_wake_name()` now backs both is_wake() and strip_wake(), so the two
  cannot drift apart again.
- All three chimes render at startup instead of lazily on first use.
- Mic death is detected (arecord exit) and run() exits so systemd restarts it, instead of
  sitting active but deaf.
- Per-turn try/except: one bad turn logs a traceback and returns to wake mode instead of
  killing the loop.
- listen.log rotates at 5 MB into listen.log.1.

## 2026-12-02 — latency pass (gap 1 / gap 2)

Two user-perceived gaps: wake phrase -> chime (gap 1) and stop talking -> reply
audio (gap 2). Every turn now logs one `timing:` line (see README) so the next
change is measured, not argued.

Shipped:

- **Ack chime overlaps the agent call** (`ask_with_ack`). The ack used to play to
  completion (~1.0 s) *before* `ask_agent()` even started, adding ~1 s to every
  round (follow-up rounds too). Now the agent runs in a thread while the chime
  plays in the foreground, and both are joined before `speak()` - the ack is
  always heard before any TTS, and `overlap` in the timing line shows what it
  saved. No quality risk: same chime, same order from the user's side.
- **`CMD_END_SILENCE` 2.0 -> 1.2 s, with an endpoint guard.** 2.0 s was very
  conservative (Alexa-class endpointing is ~0.6-1.0 s). At the gate the capture
  decodes and asks `needs_more_speech()` (dangling connector/stopword such as
  "set a timer for", or a trailing comma/hyphen). If the transcript looks
  unfinished, the gate is held open to `CMD_END_SILENCE_MAX` (2.8 s) and one
  re-decode is accepted as final. Worst case is the old 2.0 s cadence plus one
  decode; the normal case saves 0.8 s.
- **No chime during capture.** The guard only ever extends the *capture*; the ack
  is played by the caller after `capture_command()` returns, so nothing is ever
  emitted into the far-field mic while audio is still being collected.
- **Both whisper models warmed at startup.** `run()` called `_whisper()` with no
  argument, which warms only `base.en`; the wake path uses `tiny.en`, so the
  first wake after every restart paid a cold model load.
- **Per-turn timing line** (`fmt_timing`): `close / wake / chime / cmd / cmd_dec /
  ack / agent / overlap / tts / play`, one line per round, same log.

Measured (this box, 4 cores, live loop running, TV talk in the room):

- Decode, `tiny.en` beam 1 no-VAD on 18 saved far-field wake segments: median
  0.50 s, mean 0.83 s (contended; ~0.3 s when idle). `base.en` beam 5 + VAD on 29
  saved segments: median 0.98 s, mean 2.9 s (a few long clips with whisper's
  temperature fallback dominate the mean).
- Chime lengths (from the cached wavs): `up` 1.30 s, `ack` 1.00 s, `down`
  0.58 s. Measured `ack` playback through `chime()` is 1.32 s (ffmpeg spawn +
  `apad` drain included).
- Real `ask_with_ack()` round against the live agent: `ack=1.32 agent=7.53
  overlap=1.32` - the ack was completely hidden under the agent call. Before
  this change those 1.32 s were serial.
- piper render (serial, sentence by sentence, then played): 1.90 s for one
  sentence, 3.97 s for two on this box while the loop was decoding. That is now
  the **largest remaining gap-2 component**.
- Fixed savings: gap 1 unchanged (0.375 s + wake decode). Gap 2: trailing
  silence 2.0 -> 1.2 s (0.8 s) + ack folded into the agent call (1.32 s
  measured) = **~2.1 s per reply**, before any model change.
- End-to-end caveat: the M1A's echo cancellation (plus far-field gating) means
  audio injected through the speaker does not reach the mic, so a full
  wake-to-reply number has to come from a human saying the wake phrase and
  reading the `timing:` line. Components above are measured, not estimated.

Next lever (not done here): render and play sentence 1 while sentence 2 is still
rendering. `speak()` currently renders the whole reply, then plays it, so a
two-sentence answer pays ~4 s of silence before the first word.

Deliberately NOT changed:

- **`cpu_threads` / `condition_on_previous_text`.** Measured 0 / 2 / 4 / explicit
  4 on both models: no variant was reliably faster (`cpu_threads=0` already means
  4 on this build), and `condition_on_previous_text=False` changed transcripts
  (13/18 wake, 27/29 command), i.e. not quality-neutral. Rejected. (Noted for
  later: that repetition-loop hallucination in the log - "I was very happy to
  have a great day." x3 - is the `condition_on_previous_text` failure mode, so it
  may be worth its own careful A/B on the wake path only.)
- **`SEG_END_SILENCE` 0.35 -> 0.30/0.25.** 0.30 is a literal no-op: the silence
  counter advances in 0.125 s `CHUNK` steps, so 0.35 and 0.30 both cut at
  0.375 s. 0.25 would cut one frame earlier and save 0.125 s; on the 17 saved
  wake segments from 2026-12-02 the longest *internal* pause is 0.12 s (one
  frame), so nothing would have split - but accepted samples only cover wakes
  that succeeded (survivorship bias), and no fragment-merge guard exists to
  recover a "hey ... pudgy" that does split. 0.125 s is not worth a wake-recall
  regression, so 0.35 stays.
- **Trimming silence before decoding** (rejected earlier today): 39 samples, ~20 %
  decode saving but transcripts changed (tiny.en identical 21/39), so no.
