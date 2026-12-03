"""Hermetic tests for the 2026-12-03 platform abstraction (stage 1).

No audio device is touched: only argv construction and selection are tested.

The Linux strings are PINNED on purpose. The systemd unit runs
`pudgy_voice.py run` on this backend, so a refactor that quietly changes the
card path, the rate, or drops `sg audio -c` would break the live device without
any test noticing -- exactly the failure this file exists to prevent.

Run: python3 -m unittest tests.test_voice_units -v   (collected via the runner)
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pudgy_voice as pv  # noqa: E402
import pv_backends as pb  # noqa: E402


class BackendSelectionTest(unittest.TestCase):
    def test_explicit_linux(self):
        b = pb.get_backend("linux")
        self.assertIsInstance(b, pb.LinuxBackend)
        self.assertEqual(b.name, "linux")

    def test_explicit_darwin(self):
        b = pb.get_backend("darwin")
        self.assertIsInstance(b, pb.DarwinBackend)
        self.assertEqual(b.name, "darwin")
        self.assertEqual(b.device, pb.DEFAULT_DARWIN_DEVICE)

    def test_darwin_device_override(self):
        self.assertEqual(pb.get_backend("darwin", ":2").device, ":2")
        # an empty device falls back to the default, never to "" (ffmpeg would
        # interpret "" as "list devices" and exit)
        self.assertEqual(pb.get_backend("darwin", "").device, ":default")

    def test_auto_follows_platform(self):
        real = sys.platform
        try:
            sys.platform = "darwin"
            self.assertIsInstance(pb.get_backend(None), pb.DarwinBackend)
            sys.platform = "linux"
            self.assertIsInstance(pb.get_backend(None), pb.LinuxBackend)
        finally:
            sys.platform = real

    def test_unknown_backend_raises(self):
        with self.assertRaises(pb.BackendError):
            pb.get_backend("windows")


class LinuxArgvPinnedTest(unittest.TestCase):
    """Byte-identical to the strings used before the refactor (2026-12-03)."""

    def setUp(self):
        self.b = pb.LinuxBackend()

    def test_capture_argv(self):
        self.assertEqual(
            self.b.capture_argv(),
            ["sg", "audio", "-c",
             "arecord -D hw:1,0 -f S16_LE -r 16000 -c 1 -q -t raw"])

    def test_play_argv_aplay_for_48k_stereo_wav(self):
        # No real wav is needed: the format probe fails -> ffmpeg path. The
        # aplay argv is pinned through play_argv() with a stub probe instead.
        real = pb._wav_is_48k_stereo
        try:
            pb._wav_is_48k_stereo = lambda path: True
            self.assertEqual(
                self.b.play_argv("/tmp/x.wav", 0.6, True),
                ["sg", "audio", "-c", "aplay -q -D hw:1,0 /tmp/x.wav"])
        finally:
            pb._wav_is_48k_stereo = real

    def test_play_argv_ffmpeg_for_chime(self):
        self.assertEqual(
            self.b.play_argv("/tmp/x.wav", 0.6, False),
            ["sg", "audio", "-c",
             "ffmpeg -hide_banner -loglevel error -i /tmp/x.wav "
             "-af volume=0.6,apad=pad_dur=0.25 -f alsa -ar 48000 -ac 2 hw:1,0"])

    def test_custom_card_reaches_both_paths(self):
        b = pb.LinuxBackend("hw:3,0")
        self.assertIn("hw:3,0", b.capture_argv()[-1])
        self.assertIn("hw:3,0", b.play_argv("/tmp/x.mp3", 1.0, True)[-1])

    def test_describe_mentions_the_card(self):
        self.assertIn("hw:1,0", self.b.describe())


class DarwinArgvTest(unittest.TestCase):
    def setUp(self):
        self.b = pb.DarwinBackend(":1")

    def test_capture_argv_is_avfoundation(self):
        self.assertEqual(
            self.b.capture_argv(),
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-f", "avfoundation", "-i", ":1",
             "-f", "s16le", "-ar", "16000", "-ac", "1", "-"])

    def test_play_argv_is_afplay(self):
        self.assertEqual(self.b.play_argv("/tmp/x.wav", 1.0, True),
                         ["afplay", "/tmp/x.wav"])

    def test_no_sg_anywhere(self):
        self.assertNotIn("sg", self.b.capture_argv())
        self.assertNotIn("sg", self.b.play_argv("/tmp/x.wav", 0.6, False))

    def test_describe_mentions_the_device(self):
        self.assertIn(":1", self.b.describe())

    def test_capture_proc_detaches_stdin(self):
        real = pb.subprocess.Popen
        seen = {}

        def fake_popen(argv, **kwargs):
            seen["argv"] = argv
            seen["kwargs"] = kwargs
            return "PROC"

        pb.subprocess.Popen = fake_popen
        try:
            self.assertEqual(self.b.capture_proc(), "PROC")
        finally:
            pb.subprocess.Popen = real
        self.assertIs(seen["kwargs"]["stdin"], pb.subprocess.DEVNULL)


class BackendCheckTest(unittest.TestCase):
    def test_linux_check_raises_when_sg_missing(self):
        b = pb.LinuxBackend()
        real = pb.shutil.which
        try:
            pb.shutil.which = lambda name: None
            with self.assertRaises(pb.BackendError) as ctx:
                b.check()
            self.assertIn("sg missing", str(ctx.exception))
        finally:
            pb.shutil.which = real

    def test_darwin_check_hints_brew(self):
        b = pb.DarwinBackend()
        real = pb.shutil.which
        try:
            pb.shutil.which = lambda name: None
            with self.assertRaises(pb.BackendError) as ctx:
                b.check()
            self.assertIn("brew install ffmpeg", str(ctx.exception))
        finally:
            pb.shutil.which = real

    def test_darwin_check_passes_with_ffmpeg(self):
        b = pb.DarwinBackend()
        real = pb.shutil.which
        try:
            pb.shutil.which = lambda name: "/opt/homebrew/bin/" + name
            b.check()      # must not raise
        finally:
            pb.shutil.which = real


class SetBackendTest(unittest.TestCase):
    def test_set_backend_installs_and_returns(self):
        real = pv.BACKEND
        try:
            b = pv.set_backend(pb.DarwinBackend())
            self.assertIs(pv.BACKEND, b)
            self.assertEqual(pv.BACKEND.name, "darwin")
        finally:
            pv.set_backend(real)

    def test_open_mic_and_play_go_through_the_backend(self):
        """The loop must never reach ALSA directly (no literals outside pb)."""
        real = pv.BACKEND
        calls = {}

        class _Stub(pb.AudioBackend):
            name = "stub"

            def capture_proc(self):
                calls["capture"] = True
                return "PROC"

            def play(self, path, volume=1.0, raw=True):
                calls["play"] = (path, volume, raw)
                return 7

        try:
            pv.set_backend(_Stub())
            self.assertEqual(pv.open_mic(), "PROC")
            self.assertEqual(pv.play("/tmp/a.wav", 0.5, False), 7)
            self.assertEqual(calls["play"], ("/tmp/a.wav", 0.5, False))
            self.assertTrue(calls["capture"])
        finally:
            pv.set_backend(real)


class AgentCommandTest(unittest.TestCase):
    def setUp(self):
        pv.configure_agent(template=pv.AGENT_CMD, mock=False)

    def tearDown(self):
        pv.configure_agent(template=pv.AGENT_CMD, mock=False)

    def test_default_template_matches_the_old_argv(self):
        argv = pv.agent_argv("hello there", session="agent:main:voice")
        self.assertEqual(argv, ["openclaw", "agent", "--session-key",
                                "agent:main:voice", "--message", "hello there",
                                "--json"])

    def test_message_stays_one_token(self):
        argv = pv.agent_argv("remind me to call the dentist tomorrow")
        self.assertEqual(argv[argv.index("--message") + 1],
                         "remind me to call the dentist tomorrow")

    def test_custom_template_is_expanded(self):
        pv.configure_agent(template="myagent --s {session} --text {message}")
        argv = pv.agent_argv("hi", session="agent:dev")
        self.assertEqual(argv, ["myagent", "--s", "agent:dev", "--text", "hi"])

    def test_mock_agent_returns_canned_reply(self):
        pv.configure_agent(mock=True)
        self.assertEqual(pv.ask_agent("anything at all"),
                         pv.MOCK_AGENT_REPLY)

    def test_mock_agent_never_runs_a_subprocess(self):
        real = pv.subprocess.run

        def boom(*a, **k):
            raise AssertionError("mock agent must not spawn a process")

        pv.configure_agent(mock=True)
        pv.subprocess.run = boom
        try:
            self.assertEqual(pv.ask_agent("x"), pv.MOCK_AGENT_REPLY)
        finally:
            pv.subprocess.run = real

    def test_real_agent_path_still_parses_json(self):
        """A stub process returning the openclaw envelope is read as before."""
        real = pv.subprocess.run
        seen = {}

        class Res:
            returncode = 0
            stdout = ('{"result": {"meta": '
                      '{"finalAssistantVisibleText": "Reminder set."}}}')
            stderr = ""

        def fake(argv, **kwargs):
            seen["argv"] = argv
            return Res()

        pv.subprocess.run = fake
        try:
            self.assertEqual(pv.ask_agent("set a timer"), "Reminder set.")
        finally:
            pv.subprocess.run = real
        self.assertEqual(seen["argv"][0], "openclaw")
