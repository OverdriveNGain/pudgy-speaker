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
