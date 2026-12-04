"""OpenClaw agent subprocess bridge with concurrent ack chime overlap."""
from __future__ import annotations

import json
import shlex
import subprocess
import threading
import time
from collections.abc import Callable

from pudgy.chime import ChimePlayerProto
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState

MOCK_AGENT_REPLY: str = (
    "Mock agent online. This is a canned development reply, "
    "served without contacting the OpenClaw gateway."
)


def build_agent_argv(prompt: str, *, template: str, session: str) -> list[str]:
    """Expand the agent command template into an argv list, keeping `{message}` intact."""
    try:
        tokens = shlex.split(template)
    except ValueError as exc:
        raise ValueError(f"invalid agent_cmd_template: {exc}") from exc
    if not tokens:
        raise ValueError("agent_cmd_template is empty")
    argv: list[str] = []
    for tok in tokens:
        tok = tok.replace("{session}", session)
        if "{message}" in tok:
            tok = tok.replace("{message}", prompt)
        argv.append(tok)
    return argv


class AgentClient:
    """Sends voice prompts to OpenClaw (or mock mode) while overlapping the ack chime."""

    def __init__(
        self,
        settings: Settings,
        chime: ChimePlayerProto,
        state: LoopState,
        logger: VoiceLogger,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        perf_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._settings = settings
        self._chime = chime
        self._state = state
        self._logger = logger
        self._runner = runner
        self._perf_clock = perf_clock
        self._mock_logged = False

    def ask(self, text: str, *, timeout: float | None = None) -> str:
        """Query the agent synchronously and return plain spoken reply text."""
        prompt = (
            f"{text}\n\n"
            "[source: voice; voice device: reply in ENGLISH only, plain text, "
            "max 2 short sentences, no markdown, no emoji, this is read aloud by TTS]"
        )
        if self._settings.mock_agent:
            if not self._mock_logged:
                self._mock_logged = True
                self._logger.log(
                    "agent: MOCK MODE active -- replies are canned, the OpenClaw "
                    "gateway is NOT contacted (--mock-agent)"
                )
            self._logger.log(f"agent (mock): {text[:120]!r}")
            return MOCK_AGENT_REPLY

        try:
            cmd = build_agent_argv(
                prompt,
                template=self._settings.agent_cmd_template,
                session=self._settings.agent_key,
            )
        except ValueError as exc:
            self._logger.log(f"agent: invalid command template: {exc}")
            return "Sorry, something went wrong."
        effective_timeout = self._settings.agent_timeout if timeout is None else timeout
        try:
            res = self._runner(
                cmd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
        except subprocess.TimeoutExpired:
            return "Sorry, that took too long."
        except OSError as exc:
            self._logger.log(f"agent: failed to run {cmd[0]!r}: {exc}")
            return "Sorry, something went wrong."

        out = (res.stdout or "").strip()
        stderr_tail = (res.stderr or "")[-200:]
        if res.returncode != 0:
            self._logger.log(f"agent: non-zero exit (rc={res.returncode}) {stderr_tail}")
            return "Sorry, something went wrong."
        if not out:
            self._logger.log(f"agent: empty stdout (rc={res.returncode}) {stderr_tail}")
            return "Sorry, something went wrong."

        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            self._logger.log(f"agent: non-JSON stdout (rc={res.returncode}): {out[:200]!r}")
            return "Sorry, something went wrong."
        if not isinstance(data, dict):
            self._logger.log(f"agent: unexpected JSON root {type(data).__name__}")
            return "Sorry, something went wrong."

        result = data.get("result")
        meta = result.get("meta") if isinstance(result, dict) else None
        raw_reply = meta.get("finalAssistantVisibleText") if isinstance(meta, dict) else ""
        return str(raw_reply or "").strip()

    def ask_with_ack(self, text: str, timing: dict[str, float] | None = None) -> str:
        """Ask the agent in a worker thread while playing the ack chime in parallel."""
        self._state.set_phase(Phase.THINK)
        if timing is not None and "ack" in timing:
            # Ack chime already overlapped Whisper STT decode during capture.
            t0 = self._perf_clock()
            reply = self.ask(text)
            timing["agent"] = self._perf_clock() - t0
            return reply

        reply_box: str | None = None
        error: BaseException | None = None
        agent_s = 0.0

        def work() -> None:
            nonlocal reply_box, error, agent_s
            t0 = self._perf_clock()
            try:
                reply_box = self.ask(text)
            except BaseException as exc:  # re-raised after ack finishes
                error = exc
            finally:
                agent_s = self._perf_clock() - t0

        th = threading.Thread(target=work, daemon=True, name="agent-call")
        th.start()
        t_ch = self._perf_clock()
        try:
            try:
                rc = self._chime.play("ack")
            except Exception as exc:  # chime failure must never abort a live agent turn
                rc = -1
                self._logger.log(f"ack chime failed ({exc})")
            ack_s = self._perf_clock() - t_ch
        finally:
            th.join()
        self._logger.log(f"ack played (rc={rc}, {int(ack_s * 1000)}ms)")
        if error is not None:
            raise error
        if timing is not None:
            timing["ack"] = ack_s
            timing["agent"] = agent_s
            timing["overlap"] = min(ack_s, agent_s)
        return str(reply_box or "")
