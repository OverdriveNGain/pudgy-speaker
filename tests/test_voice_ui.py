"""Hermetic tests for the dev dashboard (2026-12-03, stage 2).

Everything here is headless: `render()` is a pure function, the state object is
plain Python, and the loop itself is replaced by a stub. No mic, no terminal.

Run: python3 -m unittest tests.test_voice_units -v   (collected via the runner)
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import pudgy_voice as pv  # noqa: E402
import pv_ui  # noqa: E402


def snapshot(**over) -> dict:
    """A state snapshot with the fields the layout reads."""
    base = {
        "started": time.time() - 65,
        "phase": pv.PHASE_IDLE,
        "phase_at": time.time(),
        "level": 0.0,
        "peak": 0.0,
        "transcript": "",
        "reply": "",
        "timings": {},
        "turn": 0,
        "wakes": 0,
        "stopping": False,
        "backend": "linux ALSA hw:1,0 (sg audio)",
        "device": "",
        "agent": "agent:main:voice",
        "last_error": "",
        "now": time.time(),
    }
    base.update(over)
    return base


class RenderTest(unittest.TestCase):
    def test_exact_geometry(self):
        for w, h in ((100, 30), (40, 10), (160, 50)):
            lines = pv_ui.render(snapshot(), [], w, h)
            self.assertEqual(len(lines), h, (w, h))
            for line in lines:
                self.assertEqual(len(line), w, (w, h, line))

    def test_phase_and_counters_are_visible(self):
        lines = pv_ui.render(snapshot(phase=pv.PHASE_CAPTURE, turn=3,
                                      wakes=2), [], 100, 30)
        head = lines[0]
        self.assertIn("capturing", head)
        self.assertIn("turns 3", head)
        self.assertIn("wakes 2", head)

    def test_help_overlay_replaces_the_body(self):
        lines = pv_ui.render(snapshot(), [], 100, 30, help_on=True)
        text = "\n".join(lines)
        self.assertIn("q  quit", text)
        self.assertIn("--mock-agent", text)

    def test_help_off_shows_the_footer_keys(self):
        text = "\n".join(pv_ui.render(snapshot(), [], 100, 30))
        self.assertIn("q quit", text)
        self.assertIn("l log filter", text)

    def test_log_tail_is_rendered_once_with_one_timestamp(self):
        rows = [(time.time(), "run: started (agent=agent:main:voice)"),
                (time.time(), "WAKE: 'hey pudgy'")]
        lines = pv_ui.format_log_lines(rows)
        out = "\n".join(pv_ui.render(snapshot(), lines, 100, 30))
        self.assertIn("run: started", out)
        for line in out.splitlines():
            if "run: started" in line:
                stamps = re.findall(r"\d\d:\d\d:\d\d", line)
                self.assertEqual(len(stamps), 1, line)

    def test_level_meter_localises_the_gate(self):
        bar = pv_ui._level_bar(0.5)
        self.assertEqual(len(bar), pv_ui.METER_WIDTH)
        self.assertIn("|", bar)          # the SILENCE_RMS marker
        # a loud chunk fills the bar past the gate marker
        self.assertGreater(bar.rindex("#"), bar.index("|"))

    def test_silent_mic_has_no_bars(self):
        bar = pv_ui._level_bar(0.0)
        self.assertNotIn("#", bar)

    def test_gate_marker_position_matches_the_constant(self):
        bar = pv_ui._level_bar(0.0)
        pos = bar.index("|")
        frac = (20 * __import__("math").log10(pv.SILENCE_RMS)
                - pv_ui.LEVEL_FLOOR_DB) / (0 - pv_ui.LEVEL_FLOOR_DB)
        self.assertEqual(pos, int(round(frac * (pv_ui.METER_WIDTH - 1))))

    def test_timing_bars_are_labelled_in_order(self):
        t = {"close": 0.38, "wake": 0.31, "chime": 1.3, "play": 3.1}
        lines = pv_ui.render(snapshot(timings=t), [], 100, 60)
        # Look only at the timing rows ("  close  0.38s  ###") so the footer's
        # "wake tiny.en" cannot be mistaken for a bar.
        rows = [ln for ln in lines if re.search(r"\d+\.\d\ds\s+#", ln)]
        self.assertEqual(len(rows), 4)
        labels = [r.split()[0] for r in rows]
        self.assertEqual(labels, ["close", "wake", "chime", "play"])
        self.assertIn("0.38s", rows[0])

    def test_transcript_and_reply_are_shown_and_truncated(self):
        long_reply = "y" * 400
        lines = pv_ui.render(snapshot(transcript="hey pudgy what time is it",
                                      reply=long_reply), [], 80, 30)
        self.assertIn("hey pudgy what time is it", "\n".join(lines))
        for line in lines:
            self.assertLessEqual(len(line), 80)

    def test_tiny_terminal_never_raises(self):
        lines = pv_ui.render(snapshot(timings={"cmd": 1.0}), [], 10, 1)
        self.assertGreaterEqual(len(lines), 10)

    def test_log_filter_keeps_key_events_only(self):
        rows = [(time.time(), "run: started"), (time.time(), "noise line")]
        all_lines = pv_ui.format_log_lines(rows, show_all=True)
        key_lines = pv_ui.format_log_lines(rows, show_all=False)
        self.assertEqual(len(all_lines), 2)
        self.assertEqual(len(key_lines), 1)
        self.assertIn("run: started", key_lines[0])


class LoopStateTest(unittest.TestCase):
    def test_phase_transitions_are_recorded(self):
        st = pv.LoopState()
        for phase in (pv.PHASE_WAKE, pv.PHASE_CAPTURE, pv.PHASE_THINK,
                      pv.PHASE_SPEAK, pv.PHASE_FOLLOWUP, pv.PHASE_IDLE):
            st.set_phase(phase)
            self.assertEqual(st.snapshot()["phase"], phase)

    def test_phase_timestamp_only_moves_on_change(self):
        st = pv.LoopState()
        st.set_phase(pv.PHASE_SPEAK)
        first = st.snapshot()["phase_at"]
        time.sleep(0.01)
        st.set_phase(pv.PHASE_SPEAK)
        self.assertEqual(st.snapshot()["phase_at"], first)

    def test_level_updates_and_peak_decays(self):
        st = pv.LoopState()
        st.observe_level(0.5)
        self.assertAlmostEqual(st.snapshot()["level"], 0.5)
        self.assertAlmostEqual(st.snapshot()["peak"], 0.5)
        for _ in range(5):
            st.observe_level(0.0)
        peak = st.snapshot()["peak"]
        self.assertGreater(peak, 0.0)
        self.assertLess(peak, 0.5)

    def test_reset_meter(self):
        st = pv.LoopState()
        st.observe_level(0.9)
        st.reset_meter()
        snap = st.snapshot()
        self.assertEqual(snap["level"], 0.0)
        self.assertEqual(snap["peak"], 0.0)

    def test_snapshot_is_a_copy(self):
        st = pv.LoopState()
        st.set_reply("hello", {"cmd": 1.0})
        snap = st.snapshot()
        snap["timings"]["cmd"] = 99
        self.assertEqual(st.snapshot()["timings"]["cmd"], 1.0)
        self.assertEqual(st.snapshot()["turn"], 1)

    def test_concurrent_writers_do_not_crash(self):
        st = pv.LoopState()

        def worker(n):
            for i in range(200):
                st.observe_level(i / 200)
                st.set_transcript(f"t{n}-{i}")
                st.snapshot()

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertGreaterEqual(st.snapshot()["level"], 0.0)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self._log = pv.LOG
        pv.LOG = tempfile.NamedTemporaryFile(delete=False, suffix=".log").name
        pv.notify_reset()
        self.ctl = pv_ui.Controller()

    def tearDown(self):
        pv.LOG = self._log

    def test_l_toggles_the_filter(self):
        self.assertTrue(self.ctl.show_all)
        self.ctl.handle("l")
        self.assertFalse(self.ctl.show_all)
        self.ctl.handle("l")
        self.assertTrue(self.ctl.show_all)

    def test_question_toggles_help(self):
        self.ctl.handle("?")
        self.assertTrue(self.ctl.help_on)

    def test_q_quits(self):
        self.ctl.handle("q")
        self.assertTrue(self.ctl.quit)

    def test_d_dumps_the_state_to_the_log(self):
        pv.STATE.set_phase(pv.PHASE_THINK)
        self.ctl.handle("d")
        with open(pv.LOG) as fh:
            self.assertIn("dev ui: state dump", fh.read())
        self.assertIn("phase", pv_ui.dump_state(pv.STATE.snapshot()))

    def test_r_resets_the_meter(self):
        pv.STATE.observe_level(0.8)
        self.ctl.handle("r")
        self.assertEqual(pv.STATE.snapshot()["peak"], 0.0)

    def test_frame_has_the_requested_geometry(self):
        frame = self.ctl.frame(88, 24)
        self.assertEqual(len(frame), 24)
        self.assertTrue(all(len(l) == 88 for l in frame))


class HeadlessIsolationTest(unittest.TestCase):
    def test_importing_pudgy_voice_does_not_import_the_ui(self):
        code = (
            "import sys, pudgy_voice\n"
            "print('pv_ui' in sys.modules)\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "False", out.stderr)

    def test_run_subcommand_never_imports_the_ui(self):
        """`--headless`/`run` must not even load curses or pv_ui."""
        code = (
            "import sys, pudgy_voice as pv\n"
            "pv.run = lambda *a, **k: 0\n"
            "pv.get_backend = lambda *a, **k: type('B', (), {\n"
            "    'name': 'stub', 'check': lambda self: None,\n"
            "    'describe': lambda self: 'stub'})()\n"
            "pv.main(['run'])\n"
            "pv.main(['--headless'])\n"
            "print('pv_ui' in sys.modules, 'curses' in sys.modules)\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "False False", out.stderr)

    def test_bare_run_dispatches_to_the_ui(self):
        """No subcommand -> pv_ui.main_ui (patched, so nothing starts here)."""
        code = (
            "import sys, types, pudgy_voice as pv\n"
            "pv.get_backend = lambda *a, **k: type('B', (), {\n"
            "    'name': 'stub', 'check': lambda self: None,\n"
            "    'describe': lambda self: 'stub'})()\n"
            "mod = types.ModuleType('pv_ui')\n"
            "mod.main_ui = lambda *a, **k: 42\n"
            "sys.modules['pv_ui'] = mod\n"
            "print(pv.main([]))\n"
        )
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "42", out.stderr)

    def test_script_invocation_shares_module_state_with_ui(self):
        """Running pudgy_voice.py as __main__ must share state with pv_ui."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sitecustomize = (
                "import shutil, sys, types\n"
                "shutil.which = lambda name: f'/usr/bin/{name}'\n"
                "mod = types.ModuleType('pv_ui')\n"
                "def main_ui():\n"
                "    import pudgy_voice as pv\n"
                "    print(pv is sys.modules['__main__'], pv.BACKEND.name,\n"
                "          getattr(pv.BACKEND, 'device', None), pv._MOCK_AGENT)\n"
                "    return 0\n"
                "mod.main_ui = main_ui\n"
                "sys.modules['pv_ui'] = mod\n"
            )
            with open(os.path.join(tmpdir, "sitecustomize.py"), "w") as fh:
                fh.write(sitecustomize)
            env = os.environ.copy()
            env["PYTHONPATH"] = (
                tmpdir + os.pathsep + env["PYTHONPATH"]
                if env.get("PYTHONPATH") else tmpdir
            )
            out = subprocess.run(
                [sys.executable, os.path.join(REPO, "pudgy_voice.py"),
                 "--backend", "darwin", "--device", ":2", "--mock-agent"],
                cwd=REPO, env=env, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "True darwin :2 True", out.stderr)


class MainUiLifecycleTest(unittest.TestCase):
    """q / Ctrl-C path: the loop is stopped and the mic is released."""

    def setUp(self):
        self._run = pv.run
        self._loop = pv_ui._ui_loop
        self._term = pv.terminate_mic
        self._log = pv.LOG
        pv.LOG = tempfile.NamedTemporaryFile(delete=False, suffix=".log").name
        self.seen = {}

    def tearDown(self):
        pv.run = self._run
        pv_ui._ui_loop = self._loop
        pv.terminate_mic = self._term
        pv.LOG = self._log

    def test_main_ui_starts_and_stops_the_loop(self):
        def fake_run(seconds=None, once=False, stop_event=None):
            self.seen["ran"] = True
            stop_event.wait(5)
            self.seen["stopped"] = stop_event.is_set()
            return 0

        def fake_loop():
            # the UI exits immediately, like pressing q on the first frame
            return 0

        pv.run = fake_run
        pv_ui._ui_loop = fake_loop
        pv.terminate_mic = lambda: self.seen.setdefault("mic", True)
        rc = pv_ui.main_ui()
        self.assertEqual(rc, 0)
        self.assertTrue(self.seen.get("ran"))
        self.assertTrue(self.seen.get("stopped"))
        self.assertTrue(self.seen.get("mic"))

    def test_ctrl_c_restores_and_stops(self):
        def fake_run(seconds=None, once=False, stop_event=None):
            stop_event.wait(5)
            return 0

        def raise_interrupt():
            raise KeyboardInterrupt

        pv.run = fake_run
        pv_ui._ui_loop = raise_interrupt
        pv.terminate_mic = lambda: self.seen.setdefault("mic", True)
        self.assertEqual(pv_ui.main_ui(), 0)
        self.assertTrue(self.seen.get("mic"))

    def test_main_ui_mutes_and_restores_stderr(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".log") as tf:
            log_path = tf.name
        code = (
            "import os, threading, pudgy_voice as pv, pv_ui\n"
            f"pv.LOG = {log_path!r}\n"
            "ran = threading.Event()\n"
            "def fake_run(seconds=None, once=False, stop_event=None):\n"
            "    os.write(2, b'CT2_NOISE\\n')\n"
            "    ran.set()\n"
            "    stop_event.wait(5)\n"
            "    return 0\n"
            "def fake_loop():\n"
            "    ran.wait(5)\n"
            "    return 0\n"
            "pv.run = fake_run\n"
            "pv_ui._ui_loop = fake_loop\n"
            "pv.terminate_mic = lambda: None\n"
            "pv_ui.main_ui()\n"
            "os.write(2, b'STDERR_RESTORED\\n')\n"
        )
        try:
            out = subprocess.run([sys.executable, "-c", code], cwd=REPO,
                                 capture_output=True, text=True, timeout=60)
        finally:
            try:
                os.unlink(log_path)
            except OSError:
                pass
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("CT2_NOISE", out.stderr)
        self.assertIn("STDERR_RESTORED", out.stderr)


if __name__ == "__main__":
    unittest.main()
