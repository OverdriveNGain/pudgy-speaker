"""Tests for OpenClaw AgentClient and concurrent ack chime overlap."""
from __future__ import annotations

import subprocess
import time
from dataclasses import replace

import pytest

from pudgy.agent import MOCK_AGENT_REPLY, AgentClient, build_agent_argv
from pudgy.config import ChimeDirection, Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from tests.conftest import FakeChimePlayer


class TestBuildAgentArgv:
    def test_default_template_and_message_token(self, tmp_settings: Settings) -> None:
        argv = build_agent_argv(
            "remind me to call the dentist tomorrow",
            template=tmp_settings.agent_cmd_template,
            session="agent:main:voice",
        )
        assert argv == [
            "openclaw",
            "agent",
            "--session-key",
            "agent:main:voice",
            "--message",
            "remind me to call the dentist tomorrow",
            "--json",
        ]

    def test_custom_template_is_expanded(self) -> None:
        argv = build_agent_argv(
            "hi",
            template="myagent --s {session} --text {message}",
            session="agent:dev",
        )
        assert argv == ["myagent", "--s", "agent:dev", "--text", "hi"]

    @pytest.mark.parametrize("bad_template", ["", "   ", 'openclaw --message "unclosed'])
    def test_malformed_or_empty_template_raises_and_ask_guards_it(
        self,
        bad_template: str,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        with pytest.raises(ValueError):
            build_agent_argv("hi", template=bad_template, session="s")
        client = AgentClient(
            replace(tmp_settings, agent_cmd_template=bad_template),
            FakeChimePlayer(),
            state,
            logger,
            runner=lambda *a, **k: pytest.fail("should not invoke runner"),
        )
        assert client.ask("hi") == "Sorry, something went wrong."
        assert any("invalid command template" in m for _, m in logger.recent_entries())


class TestAgentClientAsk:
    def test_mock_agent_never_runs_subprocess(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, mock_agent=True)

        def boom(*a: object, **k: object) -> subprocess.CompletedProcess[str]:
            raise AssertionError("mock agent must not spawn a process")

        client = AgentClient(settings, FakeChimePlayer(), state, logger, runner=boom)
        assert client.ask("anything at all") == MOCK_AGENT_REPLY
        assert client.ask("second call") == MOCK_AGENT_REPLY
        mock_banners = [m for _, m in logger.recent_entries() if "MOCK MODE active" in m]
        assert len(mock_banners) == 1

    def test_parses_openclaw_json_envelope(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        seen: dict[str, object] = {}

        def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            seen["argv"] = argv
            return subprocess.CompletedProcess(
                argv,
                0,
                '{"result": {"meta": {"finalAssistantVisibleText": "Reminder set."}}}',
                "",
            )

        client = AgentClient(tmp_settings, FakeChimePlayer(), state, logger, runner=fake_run)
        assert client.ask("set a timer") == "Reminder set."
        assert isinstance(seen["argv"], list)
        assert seen["argv"][0] == "openclaw"

    def test_timeout_returns_friendly_message(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        def timeout_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(argv, 1.0)

        client = AgentClient(tmp_settings, FakeChimePlayer(), state, logger, runner=timeout_run)
        assert client.ask("slow") == "Sorry, that took too long."

    def test_oserror_returns_friendly_message_and_logs(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        def missing_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(2, "No such file or directory", argv[0])

        client = AgentClient(tmp_settings, FakeChimePlayer(), state, logger, runner=missing_run)
        assert client.ask("hello") == "Sorry, something went wrong."
        assert any("failed to run" in m for _, m in logger.recent_entries())

    @pytest.mark.parametrize(
        ("rc", "stdout"),
        [
            (1, "Traceback (most recent call last): Boom!"),
            (0, ""),
            (0, "Gateway starting up... not json"),
            (0, "[1, 2, 3]"),
        ],
    )
    def test_nonzero_exit_empty_or_non_json_never_speaks_raw_stdout(
        self,
        rc: int,
        stdout: str,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(argv, rc, stdout, "stderr detail")

        client = AgentClient(tmp_settings, FakeChimePlayer(), state, logger, runner=fake_run)
        assert client.ask("hello") == "Sorry, something went wrong."


class TestAskWithAck:
    def test_agent_and_chime_run_concurrently(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        events: list[tuple[str, float]] = []
        t0 = time.perf_counter()

        def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            events.append(("agent_start", time.perf_counter() - t0))
            time.sleep(0.20)
            events.append(("agent_end", time.perf_counter() - t0))
            return subprocess.CompletedProcess(
                argv,
                0,
                '{"result": {"meta": {"finalAssistantVisibleText": "ok"}}}',
                "",
            )

        def on_play(_direction: ChimeDirection) -> None:
            events.append(("ack_start", time.perf_counter() - t0))
            time.sleep(0.20)
            events.append(("ack_end", time.perf_counter() - t0))

        chime = FakeChimePlayer(on_play=on_play)
        client = AgentClient(tmp_settings, chime, state, logger, runner=fake_run)
        timing: dict[str, float] = {}
        started = time.perf_counter()
        reply = client.ask_with_ack("hello", timing)
        elapsed = time.perf_counter() - started

        assert state.snapshot().phase == Phase.THINK
        assert reply == "ok"
        names = [n for n, _ in events]
        assert names.index("ack_start") < names.index("agent_end")
        assert names.index("agent_start") < names.index("ack_end")
        assert 0.19 <= elapsed < 0.38
        assert "ack" in timing and "agent" in timing and "overlap" in timing

    def test_fast_reply_still_waits_for_ack_and_errors_reraise_after_ack(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        order: list[str] = []

        def boom_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise RuntimeError("boom")

        def on_play(_direction: ChimeDirection) -> None:
            time.sleep(0.05)
            order.append("ack_end")

        client = AgentClient(
            tmp_settings,
            FakeChimePlayer(on_play=on_play),
            state,
            logger,
            runner=boom_run,
        )
        with pytest.raises(RuntimeError, match="boom"):
            client.ask_with_ack("hello")
        assert order == ["ack_end"]

    def test_chime_exception_still_joins_agent_and_returns_reply(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        finished = False

        def slow_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            nonlocal finished
            time.sleep(0.05)
            finished = True
            return subprocess.CompletedProcess(
                argv,
                0,
                '{"result": {"meta": {"finalAssistantVisibleText": "still works"}}}',
                "",
            )

        client = AgentClient(
            tmp_settings,
            FakeChimePlayer(raises=RuntimeError("speaker gone")),
            state,
            logger,
            runner=slow_run,
        )
        timing: dict[str, float] = {}
        assert client.ask_with_ack("hello", timing) == "still works"
        assert finished
        assert any("ack chime failed" in m for _, m in logger.recent_entries())

    def test_skips_duplicate_ack_when_stt_already_played_it(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        def ok_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                argv,
                0,
                '{"result": {"meta": {"finalAssistantVisibleText": "already acked"}}}',
                "",
            )

        chime = FakeChimePlayer()
        client = AgentClient(tmp_settings, chime, state, logger, runner=ok_run)
        timing: dict[str, float] = {"ack": 0.32, "overlap": 0.29}
        assert client.ask_with_ack("hello", timing) == "already acked"
        assert chime.played == []
        assert timing["ack"] == 0.32
        assert timing["overlap"] == 0.29
        assert "agent" in timing and timing["agent"] >= 0.0
