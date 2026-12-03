# Code review: pudgy_voice.py (M1A speaker loop)

Date: 2026-12-03. Reviewed at `bf58d63` (clean tree).
Scope: `pudgy_voice.py` (1026 lines), `tests/` (546 lines), `Makefile`,
`deploy/pudgy-voice.service`, `README.md`, `docs/NOTES.md`, plus 3 days of
`state/voice/listen.log` as behavioural evidence.

Verdict: the engineering is genuinely good for a home device loop. Latency
work is measured, the mic-buffer rewrite removed a whole class of dropped
commands, endpointing has a completeness guard, tests are hermetic. The
remaining gaps are mostly product-level (the device is silent when it fails)
and architectural (one 1k-line module, ~10 responsibilities).

Priority key: P0 = user-visible failure or safety, P1 = maintainability,
P2 = polish.

---

## 1. UX findings

### P0-1. Wake failure is completely silent, and it is the top failure mode

Evidence, `listen.log` 2026-12-02:

```
03:01:13 heard (no wake): 'The next hearing for the criminal case regarding the Toyota Ugo, it would be on January 25th.'
03:01:16 heard (no wake): 'at 1.30 p.m.'
```

Jeremy believed he had created a reminder. Nothing was created, and nothing
told him. The device simply went quiet. A whole night passed before the gap
was noticed, then a manual recheck found it.

This is not an edge case: `is_wake()` (L92) requires BOTH a prefix token
(`hey/okay/hi/yo/...`) and a fuzzy name. Say "Pudgy, remind me..." and the
prefix requirement fails the whole command. Speech is transcribed, evaluated,
and discarded with zero feedback.

Fixes, cheapest first:

1. **Heard-but-not-woken notifier (highest value per line of code).** When a
   segment is long (>= 2.5s) and contains a fuzzy wake name anywhere, or
   contains an action phrase (`remind me`, `set a`, `create`, `add`, `what
   time`), push a Telegram line: "Pudgy heard: <text> — no wake word, nothing
   was saved." Then the failure is visible within seconds instead of a day.
2. **Name-only wake after a short grace.** Per an existing personality rule,
   a bare "Pudgy, ..." is a natural way to talk to it. Accept name-only when
   the segment carries >= 0.8s of speech after the name.
3. **Feedback on a rejected long segment.** One soft descending tone (already
   exists) or a short "did you mean to talk to me?" reply, rate limited to
   once per 30s so room chatter does not become chatter back.

### P0-2. Six seconds of dead air when a wake is confirmed but nothing follows

`capture_command` L707: with `speech == 0` and not a follow-up, the capture
loop holds the mic for `time.time() - started > 6` before giving up. The user
hears the ascending chime, says nothing (or says it too quietly to clear
`SILENCE_RMS`), and the device appears frozen for six seconds.

Judge: 1.5s to 2.0s is the right ceiling for "nothing said at all"; the
existing `FOLLOWUP_WINDOW = 4.0` already covers the softer case. Constant it
(`CMD_EMPTY_MAX = 2.0`) and log the give-up reason.

### P1-1. No barge-in: the user cannot stop a reply

Audio during playback is deliberately skipped (`cursor = mic.mark()` after
`speak()`), so "hey pudgy stop" mid-reply is impossible. For 2 sentence
replies this is fine. For a long read of a list or a news summary it is a
prison.

Suggested shape: while `play()` runs, keep the mic buffer live; on a wake hit
during playback, terminate the player process and start a fresh turn. The
offset-addressed buffer already makes this cheap; the piece missing is a
`play()` that returns its `Popen` instead of blocking on `run()`.

### P1-2. `needs_followup()` is a coin flip in both directions

L389. A "?" anywhere in the last 120 characters opens the window regardless
of context (a reply that merely *quotes* a question opens it), and
`FOLLOWUP_PHRASES` matches anywhere in the string ("I'll tell you when it's
done" matches "tell me"). Conversely "Reminder set for noon" closes the
window, so a natural "actually make it 1pm" a beat later is dropped.

Two cheap improvements: require the question mark to be followed by
end-of-string or whitespace (not inside quotes), and treat a segment that
starts with an obvious correction ("no,", "actually,", "make it") as a
follow-up even in the 2s after a closing reply. Alternatively: always keep a
2s "still hot" window instead of the binary ask/heuristic.

### P2-1. No spoken read-back for reminder-like commands

The gas reminder flow worked ("Got it, I'll remind you to reimburse your car
gas. What time should I set it for?") because the agent asked a question.
When the agent instead answers "Done.", the user never hears what was
understood. For voice where transcription is fuzzy, a read-back of the parsed
fields is worth the extra second: "Reminder for the second hearing, January
25 at 1:30 PM. Right?"

### P2-2. `INCOMPLETE_TAIL` misses the case that actually happens

The list covers dangling connectors. What it does not cover is a numeric tail
("remind me at one thirty" cut after "one"), and it never triggers on the
far-field failure mode where whisper drops the tail entirely and returns a
*complete looking* shorter sentence. Not fixable by a word list alone; note
it and rely on the read-back above.

---

## 2. Safety finding

### P0-3. The voice session is a full-tool agent with an open mic

`ask_agent()` (L584) pipes any room speech into `openclaw agent --session-key
agent:main:voice`. Nothing in this repo limits what that session can do, and
`AGENT_KEY` defaults to a main-agent-derived session. Anyone in the room who
says the wake word and a sentence has the same reach as a Telegram DM.

Mitigations, in order of value:

1. Give the voice path its own agent config with a narrow tool allowlist
   (reminders, expenses, time/weather reads) and no shell, no messaging, no
   file writes.
2. Require spoken confirmation for destructive or external actions (delete a
   reminder, send a message) instead of trusting the one-shot transcript.
3. Log the transcript to the reminder `created_by` field as `voice` so every
   voice-originated write is auditable later. (Current reminders from voice
   land as `jeremy`, indistinguishable from typed ones.)

---

## 3. Code quality

### P1-3. One module, ~10 responsibilities, 1026 lines

`pudgy_voice.py` currently owns: constants/config, logging and rotation, ALSA
device handling, `MicBuffer`, ffmpeg chime recipes, TTS (piper + DeepSeek
fallback + sentence joining), the agent bridge, the capture state machine,
wake detection, and the CLI. This is past the workspace's own 400 line rule
and it makes the risky parts (the loop) hard to test in isolation.

Suggested split, no behaviour change:

```
pudgy_voice.py      CLI + run() loop only
pv_config.py        constants, Settings dataclass
pv_audio.py         alsa(), open_mic(), play(), MicBuffer, _level, _scan_levels
pv_chime.py         ensure_chime(), chime()
pv_tts.py           piper_wav(), synthesize(), speak(), speakable()
pv_wake.py          WAKE_*, looks_like_wake_name(), is_wake(), strip_wake()
pv_capture.py       capture_command(), Capture, needs_more_speech()
pv_agent.py         ask_agent(), ask_with_ack()
```

The tests already import `pudgy_voice as pv` for everything, so a shim
re-export keeps them green during the move.

### P1-4. `speak()` has a duplicated import and an unguarded fallback

L494 to L543. `sys.path.insert` and `import nest_say` appear twice; the
fallback branch re-translates without the `or spoken` guard used in the first
branch, so a failed translation can hand `None` to `nest_say.tts()`. Also the
wav/mp3 cleanup sits in a loop that swallows `OSError` but not a `tts()`
failure, which would leave temp files behind. Extract one
`_translate_if_tagalog(text) -> str` helper and one `try/finally` for temp
files.

### P1-5. `ask_agent()` ignores the exit code and trusts raw stdout

L584. `res.returncode` is never checked. On a JSON parse failure the raw
stdout is returned and spoken aloud (L604), which can be a traceback, a
gateway banner, or a crash dump read by TTS. Gate on `returncode == 0`, and
on a parse failure return a short fixed line plus a log entry with the first
200 characters.

### P1-6. `ensure_chime()` can crash the loop at startup

L357: `subprocess.run(cmd, shell=True, check=True)`. If ffmpeg is missing or
the filter graph is rejected, `CalledProcessError` escapes `run()` before the
mic ever opens, under `Restart=always` with `RestartSec=3`, so systemd turns
it into a tight crash loop. Catch, log, and fall back to a plain sine via
`aplay`, or carry on without a chime.

### P2-3. Shell string assembly for audio paths

`alsa()` takes one command string and `play()` interpolates `path` into it
unquoted. Paths are internal today (`state/voice/*.wav`), so this is a smell
rather than a vulnerability, but any future per-user file (say, a recorded
note played back) breaks on a space. Pass argv lists to `sg -c` via a
`subprocess.run(["sg", "audio", "-c", " ".join(shlex.quote(a) for a in argv)])`
helper.

### P2-4. Multi-round timing overwrites round 1

In `run()`, `timing` is rebuilt for every follow-up round (L900 area), so
round 2's `timing:` line has no `close/wake/chime` fields and round 1's line
loses `ack/agent` for comparison. Prefix keys per round (`r2.cmd=...`) or key
the dict by round number.

### P2-5. `WAKE_VERIFY` mixes phrasal English with phonetic variants

L69 contains `"put your"`, `"pud you"`, `"budget"`, `"fudge"`. Combined with
the fuzzy `difflib` matcher at 0.66, the false-wake surface is wider than it
looks: "put your" is an extremely common phrase and needs only a preceding
"hey/okay" to fire. The logs are the fix: mine `heard (no wake)` lines for
real near-misses and prune anything that appears as ordinary speech.

### P2-6. Typed surface is lost at the whisper boundary

`_WHISPER: dict[str, object]` and `model.transcribe(...)` untyped means the
one genuinely dynamic dependency is invisible to the type checker. A small
`Protocol` for `transcribe(audio, language, **kwargs) -> tuple[Iterable[Segment], Any]`
plus a `_models: dict[str, WhisperModelProto]` buys real coverage.

---

## 4. Tests and tooling

### P1-7. Duplicate test classes, import-time global mutation

`tests/test_voice_units.py` defines `NeedsFollowupTest` **and**
`TestNeedsFollowup` for the same function, and rebinds `pv.LOG` at module
import (a deliberate hack, documented, but it makes the module order
dependent). The latency tests are re-exported into the units module through a
`_EXTRA_TEST_CASES` tuple kept alive only "so pyflakes stays clean". A
`conftest.py` with a `pv.LOG` fixture and normal pytest discovery removes all
three hacks.

### P1-8. Untested seams that have already broken once

- `ensure_chime()` cache logic: the version file can match while the wav is
  missing or truncated. There is a fix in place but no test pinning it.
- `speak()` fallback path (piper unavailable to DeepSeek TTS).
- `ask_agent()` JSON / non-JSON / empty-stdout / timeout branches.
- `speakable()` markdown and URL stripping.

All four are pure functions or trivially fakeable subprocess calls.

### P2-7. No dependency manifest or preflight

`README.md` L209 lists packages and binaries in prose. Add
`requirements.txt` plus `make doctor` that checks: `faster_whisper` imports,
`piper` binary present, `PIPER` model file present, `ffmpeg`, `arecord`,
`aplay`, `sg` present, and the mic opens at `hw:1,0`. A card order change
after reboot is the classic failure and the doctor would say so in one line
instead of a silent 5 minute debugging session.

### P2-8. The log is a goldmine with no analysis path

`listen.log` already records `heard (no wake)` transcripts, per-turn
`timing:` lines, and accept/reject audio samples. Nothing summarizes them.
A `scripts/voice_stats.py` printing, over the last N days: wake hit rate,
p50/p90 `wake`/`cmd`/`agent`/`tts` latencies, top rejected transcripts, and
cancelled-turn count would turn every future tuning argument into one command.
This is the single highest-leverage tooling addition, because it makes the
wake-word corpus quantifiable.

---

## 5. What is already good (do not regress)

- The absolute-offset `MicBuffer` design. Offset addressing is why a command
  spoken during transcription is recoverable; the tests pin it well.
- The ack chime overlapping the agent call, with `overlap` in the timing line.
- The endpoint completeness guard, with the note about the 0.125s CHUNK
  quantisation of both silence constants. That comment saves the next reader
  an hour.
- `arecord` death detection unloading into systemd restart instead of spinning
  deaf forever.
- Log rotation plus 20-sample accept/reject retention.
- Every empirical constant carries a date and a reason. Keep doing that.

---

## 6. Suggested order of work

1. P0-1 heard-but-not-woken Telegram notifier, plus name-only wake acceptance.
2. P0-3 narrow the voice agent tool surface.
3. P0-2 drop the empty-capture ceiling 6.0 to 2.0.
4. P2-8 `voice_stats.py`, so 1 and 5 can be argued with numbers.
5. P1-3 module split (mechanical, tests as the safety net).
6. P1-6 chime crash guard, P1-5 exit code check, P1-4 `speak()` cleanup.
7. P1-1 barge-in, P1-7 test hygiene, P2-7 `make doctor`.
