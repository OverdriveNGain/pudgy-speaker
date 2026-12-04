"""Tests for dev dashboard rendering/lifecycle and CLI/--headless isolation."""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from pudgy import ui as pv_ui
from pudgy.cli import build_loop, build_parser
from pudgy.cli import main as cli_main
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopSnapshot, LoopState, StatePublisher
from tests.conftest import FakeAudioBackend

REPO = Path(__file__).resolve().parent.parent


def _snapshot(
    *,
    phase: Phase = Phase.IDLE,
    turn: int = 0,
    wakes: int = 0,
    transcript: str = "",
    reply: str = "",
    last_error: str = "",
    timings: dict[str, float] | None = None,
    wake_detector: str = "",
    last_wake_score: float | None = None,
    wake_words: tuple[str, ...] = (),
) -> LoopSnapshot:
    now = time.time()
    return LoopSnapshot(
        started=now - 65,
        phase=phase,
        phase_at=now,
        level=0.0,
        peak=0.0,
        transcript=transcript,
        reply=reply,
        timings=dict(timings or {}),
        turn=turn,
        wakes=wakes,
        stopping=False,
        backend="linux ALSA hw:1,0 (sg audio)",
        device="",
        agent="agent:main:voice",
        last_error=last_error,
        now=now,
        wake_detector=wake_detector,
        last_wake_score=last_wake_score,
        wake_words=wake_words,
    )


class TestRender:
    def test_exact_geometry(self) -> None:
        for w, h in ((100, 30), (40, 10), (160, 50)):
            lines = pv_ui.render(_snapshot(), [], w, h)
            assert len(lines) == h
            assert all(len(line) == w for line in lines)

    def test_phase_counters_help_and_footer(self) -> None:
        lines = pv_ui.render(_snapshot(phase=Phase.CAPTURE, turn=3, wakes=2), [], 100, 30)
        assert "capturing" in lines[0]
        assert "turns 3" in lines[0]
        assert "wakes 2" in lines[0]
        assert "q quit" in "\n".join(lines)

        help_lines = pv_ui.render(_snapshot(), [], 100, 30, help_on=True)
        help_text = "\n".join(help_lines)
        assert "q  quit" in help_text
        assert "--mock-agent" in help_text
        assert not any(ln.strip().startswith("log") for ln in help_lines)

        short_help = pv_ui.render(_snapshot(), [], 80, 12, help_on=True)
        assert len(short_help) == 12
        assert "q quit" in short_help[-1]

    def test_log_tail_single_timestamp_and_filter(self) -> None:
        rows = [
            (time.time(), "run: started (agent=agent:main:voice)"),
            (time.time(), "barge-in: 'stop'"),
            (time.time(), "safety: confirmed"),
            (time.time(), "noise line"),
        ]
        all_lines = pv_ui.format_log_lines(rows, show_all=True)
        key_lines = pv_ui.format_log_lines(rows, show_all=False)
        assert len(all_lines) == 4
        assert len(key_lines) == 3
        assert any("run: started" in ln for ln in key_lines)
        assert any("barge-in: 'stop'" in ln for ln in key_lines)
        assert any("safety: confirmed" in ln for ln in key_lines)

        out = "\n".join(pv_ui.render(_snapshot(), all_lines, 100, 30))
        for line in out.splitlines():
            if "run: started" in line:
                assert len(re.findall(r"\d\d:\d\d:\d\d", line)) == 1

    def test_level_meter_gate_and_timing_bars(self) -> None:
        bar = pv_ui._level_bar(0.5, silence_rms=0.012)
        assert len(bar) == pv_ui.METER_WIDTH
        assert "|" in bar
        assert bar.rindex("#") > bar.index("|")

        silent_bar = pv_ui._level_bar(0.0, silence_rms=0.012)
        assert "#" not in silent_bar
        frac = (20 * math.log10(0.012) - pv_ui.LEVEL_FLOOR_DB) / (0 - pv_ui.LEVEL_FLOOR_DB)
        assert silent_bar.index("|") == int(round(frac * (pv_ui.METER_WIDTH - 1)))

        t = {"close": 0.38, "wake": 0.31, "chime": 1.3, "play": 3.1}
        rendered = pv_ui.render(_snapshot(timings=t), [], 100, 60)
        rows = [ln for ln in rendered if re.search(r"\d+\.\d\ds\s+#", ln)]
        assert [r.split()[0] for r in rows] == ["close", "wake", "chime", "play"]

    def test_tiny_terminal_and_clipping(self) -> None:
        lines = pv_ui.render(_snapshot(timings={"cmd": 1.0}, reply="y" * 400), [], 10, 1)
        assert len(lines) >= 10
        clipped = pv_ui.render(
            _snapshot(transcript="hey pudgy what time", reply="y" * 400, last_error="mic lost"),
            [],
            80,
            30,
        )
        assert len(clipped) == 30
        assert all(len(line) == 80 for line in clipped)
        assert "error  mic lost" in "\n".join(clipped)

    def test_wake_sensitivity_and_vad_row_rendered(self) -> None:
        initial = pv_ui.render(
            _snapshot(
                wake_detector="onnx:pudgy_hey_okay_hello",
                wake_words=("hey pudgy", "okay pudgy", "hello pudgy"),
            ),
            [],
            100,
            30,
            wake_threshold=0.8,
            vad_enabled=True,
            vad_threshold=0.5,
        )
        wake_row = next(ln for ln in initial if ln.startswith(" wake "))
        words_row = next(ln for ln in initial if ln.startswith(" words "))
        assert "onnx:pudgy_hey_okay_hello" in wake_row
        assert "thr 0.80" in wake_row
        assert "vad 0.50" in wake_row
        assert "(lower=more sensitive)" in wake_row
        assert "hey pudgy, okay pudgy, hello pudgy" in words_row
        assert "wake onnx:pudgy_hey_okay" in initial[-1]

        tiny = pv_ui.render(
            _snapshot(
                wake_detector="onnx:pudgy_hey_okay_hello",
                wake_words=("hey pudgy", "okay pudgy", "hello pudgy"),
            ),
            [],
            40,
            10,
        )
        assert len(tiny) == 10
        assert all(len(line) == 40 for line in tiny)

        after_wake = pv_ui.render(
            _snapshot(
                wake_detector="onnx:pudgy_hey_okay_hello",
                last_wake_score=0.91,
                wake_words=("hey pudgy", "okay pudgy", "hello pudgy"),
            ),
            [],
            100,
            30,
            wake_threshold=0.8,
            vad_enabled=False,
            vad_threshold=0.5,
        )
        after_row = next(ln for ln in after_wake if ln.startswith(" wake "))
        assert "thr 0.80" in after_row
        assert "last 0.91" in after_row
        assert "vad off" in after_row


class TestController:
    def test_key_actions(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        ctl = pv_ui.Controller(state, logger, tmp_settings)
        initial_show_all = ctl.show_all
        assert initial_show_all
        ctl.handle("l")
        assert not ctl.show_all
        ctl.handle("?")
        assert ctl.help_on
        state.observe_level(0.8)
        ctl.handle("r")
        assert state.snapshot().peak == 0.0
        state.set_phase(Phase.THINK)
        ctl.handle("d")
        assert "dev ui: state dump" in tmp_settings.log_path.read_text(encoding="utf-8")
        frame = ctl.frame(100, 24)
        assert len(frame) == 24
        wake_row = next(ln for ln in frame if ln.startswith(" wake "))
        assert f"thr {tmp_settings.wake_threshold:.2f}" in wake_row
        assert "vad off" in wake_row  # tmp_settings disables VAD for synthetic tones
        ctl.handle("q")
        assert ctl.quit


class TestMainUiLifecycle:
    def test_main_ui_starts_stops_and_releases_mic(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
    ) -> None:
        seen: dict[str, bool] = {}

        class StubLoop:
            def __init__(self) -> None:
                self.state = state
                self.logger = logger
                self.settings = tmp_settings

            def run(
                self,
                *,
                seconds: float | None = None,
                once: bool = False,
                stop_event: threading.Event | None = None,
            ) -> int:
                seen["ran"] = True
                if stop_event is not None:
                    stop_event.wait(5)
                    seen["stopped"] = stop_event.is_set()
                return 0

            def terminate_mic(self) -> None:
                seen["mic"] = True

        rc = pv_ui.main_ui(
            StubLoop(),
            ui_runner=lambda _ctl, _log: 0,
        )
        assert rc == 0
        assert seen == {"ran": True, "stopped": True, "mic": True}
        assert state.snapshot().stopping is True

    def test_main_ui_mutes_and_restores_stderr_in_subprocess(self, tmp_path: Path) -> None:
        log_path = tmp_path / "ui.log"
        code = (
            "import os, threading\n"
            "from pathlib import Path\n"
            "from pudgy.config import Settings\n"
            "from pudgy.logging import VoiceLogger\n"
            "from pudgy.state import LoopState\n"
            "from pudgy.ui import main_ui\n"
            f"settings = Settings.from_env(Path({str(tmp_path)!r}))\n"
            f"logger = VoiceLogger(Path({str(log_path)!r}), console=True)\n"
            "state = LoopState()\n"
            "ran = threading.Event()\n"
            "class StubLoop:\n"
            "    def __init__(self):\n"
            "        self.settings, self.logger, self.state = settings, logger, state\n"
            "    def run(self, *, seconds=None, once=False, stop_event=None):\n"
            "        os.write(2, b'CT2_NOISE\\n')\n"
            "        ran.set()\n"
            "        stop_event.wait(5)\n"
            "        return 0\n"
            "    def terminate_mic(self): pass\n"
            "main_ui(StubLoop(), ui_runner=lambda _c, _l: (ran.wait(5), 0)[1])\n"
            "os.write(2, b'STDERR_RESTORED\\n')\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr
        assert "CT2_NOISE" not in out.stderr
        assert "STDERR_RESTORED" in out.stderr


class TestCliAndHeadlessIsolation:
    def test_importing_entrypoint_and_headless_never_imports_ui_or_curses(self) -> None:
        code = (
            "import sys, pudgy_voice\n"
            "from pudgy import cli\n"
            "class StubBackend:\n"
            "    name = 'stub'\n"
            "    def check(self): pass\n"
            "    def describe(self): return 'stub'\n"
            "    def list_devices(self): return []\n"
            "class StubLoop:\n"
            "    def run(self, **k): return 0\n"
            "cli.main(['run'], backend_factory=lambda *a: StubBackend(), "
            "loop_factory=lambda *a: StubLoop())\n"
            "cli.main(['--headless'], backend_factory=lambda *a: StubBackend(), "
            "loop_factory=lambda *a: StubLoop())\n"
            "print('pudgy.ui' in sys.modules, 'curses' in sys.modules)\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "False False"

    def test_cli_dispatch_subcommands_and_errors(
        self,
        tmp_settings: Settings,
        logger: VoiceLogger,
        state: LoopState,
        capsys: object,
    ) -> None:
        backend = FakeAudioBackend()
        seen: list[str] = []

        class _StubSpeaker:
            def speak(
                self,
                text: str,
                timing: dict[str, float] | None = None,
                *,
                should_stop: Callable[[], bool] | None = None,
            ) -> bool:
                seen.append(f"say:{text}")
                return False

        class _StubChimes:
            def regenerate_and_play_all(self) -> int:
                seen.append("chime")
                return 0

        class StubLoop:
            def __init__(self) -> None:
                self.settings = tmp_settings
                self.state = state
                self.logger = logger
                self._speaker = _StubSpeaker()
                self._chimes = _StubChimes()

            @property
            def speaker(self) -> _StubSpeaker:
                return self._speaker

            @property
            def chimes(self) -> _StubChimes:
                return self._chimes

            def record(self, seconds: float = 4.0) -> int:
                seen.append(f"record:{seconds}")
                return 0

            def run(
                self,
                *,
                seconds: float | None = None,
                once: bool = False,
                stop_event: threading.Event | None = None,
            ) -> int:
                seen.append("run")
                return 0

            def terminate_mic(self) -> None:
                pass

        def _run_ui(_loop: object) -> int:
            seen.append("ui")
            return 0

        with pytest.raises(SystemExit) as exc_info:
            cli_main(["--backend", "nope"])
        assert exc_info.value.code == 2

        def bad_backend(_name: str | None, _dev: str | None) -> FakeAudioBackend:
            from pudgy.backends import BackendError

            raise BackendError("no audio")

        assert cli_main([], backend_factory=bad_backend) == 2

        class CheckFailBackend(FakeAudioBackend):
            def check(self) -> None:
                from pudgy.backends import BackendError

                raise BackendError("missing binary")

        assert cli_main([], backend_factory=lambda *_: CheckFailBackend()) == 2

        wired = build_loop(tmp_settings, backend)
        assert wired.backend is backend
        assert wired.settings is tmp_settings
        assert (
            cli_main(
                ["--device", "list"],
                backend_factory=lambda *_: backend,
            )
            == 0
        )
        assert (
            cli_main(
                ["say", "hi"],
                backend_factory=lambda *_: backend,
                loop_factory=lambda *_: StubLoop(),
            )
            == 0
        )
        assert (
            cli_main(
                ["chime"],
                backend_factory=lambda *_: backend,
                loop_factory=lambda *_: StubLoop(),
            )
            == 0
        )
        assert (
            cli_main(
                ["record", "--seconds", "2"],
                backend_factory=lambda *_: backend,
                loop_factory=lambda *_: StubLoop(),
            )
            == 0
        )
        assert (
            cli_main(
                ["--backend", "darwin", "--device", ":2", "--mock-agent"],
                backend_factory=lambda *_: backend,
                loop_factory=lambda *_: StubLoop(),
                ui_entrypoint=_run_ui,
            )
            == 0
        )
        assert seen == ["say:hi", "chime", "record:2.0", "ui"]

    def test_doctor_and_stats_cli_dispatch(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        # stats works without any audio backend check; missing log prints clean message.
        monkeypatch.setattr("pudgy.cli.Settings.from_env", classmethod(
            lambda cls, **k: Settings(
                repo_dir=tmp_path,
                state_dir=tmp_path / "state",
                workspace_dir=tmp_path / "ws",
                log_path=tmp_path / "state" / "listen.log",
                piper_model_path=tmp_path / "m.onnx",
                notify_script_path=tmp_path / "n.py",
            )
        ))
        assert cli_main(["stats"]) == 0
        assert "no log at" in capsys.readouterr().out

        log_path = tmp_path / "state" / "listen.log"
        rotated_path = tmp_path / "state" / "listen.log.1"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        rotated_path.write_text("2026-12-03 09:00:00 WAKE: 'Hey Pudgy'\n", encoding="utf-8")
        log_path.write_text("2026-12-03 10:00:00 WAKE: 'Okay Pudgy'\n", encoding="utf-8")
        assert cli_main(["stats", "--days", "7"]) == 0
        assert "wakes: 2" in capsys.readouterr().out

        # Flags placed before a subcommand must not be overwritten by subparser defaults.
        ap = build_parser()
        pre_run = ap.parse_args(
            [
                "--backend",
                "darwin",
                "--device",
                ":1",
                "--mock-agent",
                "--barge-in",
                "--no-confirm-destructive",
                "run",
            ]
        )
        assert pre_run.backend == "darwin"
        assert pre_run.device == ":1"
        assert pre_run.mock_agent is True
        assert pre_run.barge_in is True
        assert pre_run.no_confirm_destructive is True

        post_run = ap.parse_args(["run", "--mock-agent", "--barge-in", "--device", ":2"])
        assert post_run.mock_agent is True
        assert post_run.barge_in is True
        assert post_run.device == ":2"

        pre_rec = ap.parse_args(["--device", ":1", "record", "--seconds", "2"])
        assert pre_rec.device == ":1"
        assert pre_rec.seconds == 2.0

        pre_wake = ap.parse_args(["--wake-model", "pudgy_hey_okay", "run"])
        assert pre_wake.wake_model == "pudgy_hey_okay"
        post_wake = ap.parse_args(["run", "--wake-model", "all"])
        assert post_wake.wake_model == "all"

        # doctor runs even when backend.check() fails and reports exit code 1.
        class _BadCheckBackend(FakeAudioBackend):
            def check(self) -> None:
                from pudgy.backends import BackendError

                raise BackendError("sg missing")

        assert cli_main(["doctor"], backend_factory=lambda *_: _BadCheckBackend()) == 1
        assert "[FAIL] backend" in capsys.readouterr().out

    def test_script_invocation_passes_flags_to_ui(self, tmp_path: Path) -> None:
        sitecustomize = (
            "import shutil, sys, types\n"
            "shutil.which = lambda name: f'/usr/bin/{name}'\n"
            "mod = types.ModuleType('pudgy.ui')\n"
            "def main_ui(loop):\n"
            "    print(loop.backend.name, getattr(loop.backend, 'device', None), "
            "loop.settings.mock_agent)\n"
            "    return 0\n"
            "mod.main_ui = main_ui\n"
            "sys.modules['pudgy.ui'] = mod\n"
        )
        (tmp_path / "sitecustomize.py").write_text(sitecustomize, encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = (
            f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}"
            if env.get("PYTHONPATH")
            else str(tmp_path)
        )
        out = subprocess.run(
            [
                sys.executable,
                str(REPO / "pudgy_voice.py"),
                "--backend",
                "darwin",
                "--device",
                ":2",
                "--mock-agent",
            ],
            cwd=REPO,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout.strip() == "darwin :2 True"

    def test_observe_tail_controller_and_cli_dispatch(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        # tail_log_lines returns [] safely when missing, strips date prefix, and filters keys.
        assert pv_ui.tail_log_lines(tmp_settings.log_path) == []
        logger.log("run: started (agent=agent:main:voice)")
        logger.log("WAKE (onnx): 'pudgy_hello' score=0.99")
        logger.log("noise background line")
        assert len(pv_ui.tail_log_lines(tmp_settings.log_path, show_all=True)) == 3
        filtered = pv_ui.tail_log_lines(tmp_settings.log_path, show_all=False)
        assert len(filtered) == 2
        assert all("noise" not in ln for ln in filtered)

        # Offline view before state.json exists shows waiting banner & zeroed meter.
        now = [1000.0]
        ctl = pv_ui.ObserveController(tmp_settings, stale_seconds=2.0, clock=lambda: now[0])
        offline_lines = ctl.frame(100, 30)
        assert "PUDGY OBSERVE (offline)" in offline_lines[0]
        assert "daemon offline" in "\n".join(offline_lines)
        assert "q detach" in offline_lines[-1]

        # Live published state renders PID, wake detector, words, reply, and help overlay.
        state.set_backend("linux ALSA hw:1,0 (sg audio)", "hw:1,0")
        state.set_phase(Phase.THINK)
        state.set_wake_detector("onnx:pudgy_hey_okay, pudgy_hello")
        state.set_wake_words(("hey pudgy", "okay pudgy", "hello pudgy"))
        state.set_wake_score(0.96)
        state.set_reply("Hello Jeremy.")
        pub = StatePublisher(
            state,
            tmp_settings.state_json_path,
            meta={
                "silence_rms": 0.012,
                "wake_model_name": "tiny.en",
                "wake_threshold": 0.8,
                "vad_enabled": True,
                "vad_threshold": 0.5,
            },
            clock=lambda: now[0],
        )
        pub.write_once()
        live_lines = ctl.frame(110, 30)
        live_text = "\n".join(live_lines)
        assert "PUDGY OBSERVE (pid " in live_lines[0]
        assert "thr 0.80" in live_text
        assert "last 0.96" in live_text
        assert "hello pudgy" in live_text
        assert "Hello Jeremy." in live_text

        ctl.handle("l")
        assert ctl.show_all is False
        ctl.handle("?")
        assert ctl.help_on is True
        assert "detach" in "\n".join(ctl.frame(100, 30))
        ctl.handle("q")
        assert ctl.quit is True

        # Stale state (> stale_seconds) falls back cleanly to offline header.
        now[0] += 10.0
        assert "PUDGY OBSERVE (offline)" in ctl.frame(100, 30)[0]

        # CLI `observe` subcommand dispatches without opening audio backends or loop.
        seen_observe: list[Settings] = []

        def _record_observe(s: Settings) -> int:
            seen_observe.append(s)
            return 0

        assert (
            cli_main(
                ["observe"],
                backend_factory=lambda *_: pytest.fail("observe must not build backend"),
                loop_factory=lambda *_: pytest.fail("observe must not build loop"),
                observe_entrypoint=_record_observe,
            )
            == 0
        )
        assert len(seen_observe) == 1
