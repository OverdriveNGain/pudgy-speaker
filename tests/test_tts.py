"""Tests for Piper TTS synthesis and nest_say Tagalog/DeepSeek fallback."""
from __future__ import annotations

import json
import subprocess
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from pudgy.backends import DarwinBackend, PlaybackProcess
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from pudgy.tts import NestSayProto, Speaker, _WarmPiperProcProto
from tests.conftest import FakeAudioBackend


def _write_fake_wav(path: Path, *, size_bytes: int = 2000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * (size_bytes // 2))


class _FakeNestSay:
    def __init__(self, media_dir: Path, *, tagalog: bool = False, fail_tts: bool = False) -> None:
        self.MEDIA_DIR = str(media_dir)
        self._tagalog = tagalog
        self._fail_tts = fail_tts
        self.translated: list[str] = []
        self.tts_inputs: list[str] = []

    def looks_tagalog(self, text: str) -> bool:
        return self._tagalog

    def translate_to_english(self, text: str) -> str | None:
        self.translated.append(text)
        return None if "nil" in text else "English translation."

    def normalize_for_tts(self, text: str) -> str:
        return text.strip()

    def tts(self, text: str, voice: str, out_wav: str) -> object:
        self.tts_inputs.append(text)
        Path(out_wav).write_bytes(b"wav")
        if self._fail_tts:
            raise RuntimeError("DeepSeek down")
        return None

    def to_mp3(self, in_wav: str, out_mp3: str) -> object:
        Path(out_mp3).write_bytes(b"mp3")
        return None


class TestPiperAndSynthesize:
    def test_piper_wav_checks_binary_model_and_size(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        out_wav = tmp_settings.state_dir / "out.wav"
        speaker_no_bin = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            which=lambda _: None,
        )
        assert not speaker_no_bin.piper_wav("hi", out_wav)

        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")

        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            idx = argv.index("--output_file") + 1
            _write_fake_wav(Path(argv[idx]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            runner=ok_runner,
            which=lambda _: str(fake_bin),
        )
        assert speaker.piper_wav("hello", out_wav)

    def test_synthesize_multi_sentence_joins_with_gap(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")
        calls: list[list[str]] = []

        def fake_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            calls.append(argv)
            if argv[0] == str(fake_bin):
                _write_fake_wav(Path(argv[argv.index("--output_file") + 1]))
            else:
                assert kwargs.get("capture_output") is True
                assert kwargs.get("timeout") == 120
                _write_fake_wav(Path(argv[-1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            runner=fake_runner,
            which=lambda _: str(fake_bin),
        )
        out_wav = tmp_settings.state_dir / "tts.wav"
        assert speaker.synthesize("First sentence. Second sentence.", out_wav)
        assert len(calls) == 3  # 2 piper calls + 1 ffmpeg concat
        assert calls[-1][0] == "ffmpeg"


class TestSpeakAndFallback:
    def test_primary_piper_path_translates_and_records_timing(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")
        backend = FakeAudioBackend()
        nest = _FakeNestSay(tmp_settings.state_dir / "media", tagalog=True)

        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            _write_fake_wav(Path(argv[argv.index("--output_file") + 1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            backend,
            state,
            logger,
            nest_say_loader=lambda: nest,
            runner=ok_runner,
            which=lambda _: str(fake_bin),
        )
        timing: dict[str, float] = {}
        speaker.speak("Kamusta", timing)
        assert state.snapshot().phase == Phase.SPEAK
        assert nest.translated == ["Kamusta"]
        assert "tts" in timing and "play" in timing
        assert backend.play_calls[0][0] == str(tmp_settings.state_dir / "tts.wav")

    def test_fallback_guards_none_translation_and_cleans_up_on_success(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        media_dir = tmp_settings.state_dir / "media"
        nest = _FakeNestSay(media_dir, tagalog=True)
        backend = FakeAudioBackend()
        speaker = Speaker(
            tmp_settings,
            backend,
            state,
            logger,
            nest_say_loader=lambda: nest,
            which=lambda _: None,  # force piper failure -> fallback
        )
        timing: dict[str, float] = {}
        speaker.speak("nil tagalog", timing)

        assert nest.tts_inputs == ["nil tagalog"]  # guarded None -> kept original string
        assert len(backend.play_calls) == 1
        assert backend.play_calls[0][0].endswith(".mp3")
        assert list(media_dir.iterdir()) == []  # temp wav and mp3 cleaned up

    def test_fallback_cleans_temp_files_when_tts_raises(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        media_dir = tmp_settings.state_dir / "media"
        nest: NestSayProto = _FakeNestSay(media_dir, fail_tts=True)
        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            nest_say_loader=lambda: nest,
            which=lambda _: None,
        )
        with pytest.raises(RuntimeError, match="DeepSeek down"):
            speaker.speak("hello")
        assert list(media_dir.iterdir()) == []

    def test_missing_nest_say_when_piper_fails_logs_instead_of_crashing(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            nest_say_loader=lambda: None,
            which=lambda _: None,
        )
        speaker.speak("hello")
        assert any("nest_say unavailable" in msg for _, msg in logger.recent_entries())

    def test_darwin_say_fallback_speaks_when_piper_and_nest_say_missing(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        say_calls: list[list[str]] = []

        def fake_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            say_calls.append(argv)
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            DarwinBackend(),
            state,
            logger,
            nest_say_loader=lambda: None,
            runner=fake_runner,
            which=lambda name: "/usr/bin/say" if name == "say" else None,
        )
        timing: dict[str, float] = {}
        speaker.speak("hello mac", timing)
        assert say_calls == [["/usr/bin/say", "hello mac"]]
        assert "play" in timing and timing["tts"] == 0.0

    def test_pipelined_multi_sentence_plays_without_concat_and_interrupts(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, sentence_gap=0.0)
        fake_bin = settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        settings.piper_model_path.write_bytes(b"onnx")
        piper_calls: list[str] = []

        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            assert argv[0] == str(fake_bin)  # no ffmpeg concat in pipelined mode
            out = Path(argv[argv.index("--output_file") + 1])
            piper_calls.append(out.name)
            _write_fake_wav(out)
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        class _InterruptBackend(FakeAudioBackend):
            def play_interruptible(
                self,
                path: str,
                *,
                volume: float = 1.0,
                raw: bool = True,
                should_stop: object = None,
                poll_interval: float = 0.05,
                timeout: float = 120.0,
            ) -> tuple[int, bool]:
                self.play_calls.append((path, volume, raw))
                # Interrupt after first sentence plays.
                return -15, True

        backend = _InterruptBackend()
        speaker = Speaker(
            settings,
            backend,
            state,
            logger,
            nest_say_loader=lambda: None,
            runner=ok_runner,
            which=lambda name: str(fake_bin) if name == "piper" else None,
        )
        timing: dict[str, float] = {}
        speaker.speak("First line. Second line. Third line.", timing, should_stop=lambda: False)
        assert len(backend.play_calls) == 1
        assert backend.play_calls[0][0].endswith("p0.wav")
        assert "tts" in timing and "play" in timing

    def test_external_translate_cmd_skips_nest_say_import(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, translate_cmd="my-tr {text}")
        fake_bin = settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        settings.piper_model_path.write_bytes(b"onnx")
        loader_calls = 0

        def fail_if_called() -> NestSayProto | None:
            nonlocal loader_calls
            loader_calls += 1
            return None

        rendered_text: list[bytes] = []

        def byte_runner(
            argv: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[bytes]:
            inp = kwargs.get("input")
            if isinstance(inp, bytes):
                rendered_text.append(inp)
            _write_fake_wav(Path(argv[argv.index("--output_file") + 1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        def text_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            assert argv == ["my-tr", "Kamusta"]
            return subprocess.CompletedProcess(argv, 0, "How are you?", "")

        speaker = Speaker(
            settings,
            FakeAudioBackend(),
            state,
            logger,
            nest_say_loader=fail_if_called,
            runner=byte_runner,
            text_runner=text_runner,
            which=lambda name: str(fake_bin) if name == "piper" else None,
        )
        speaker.speak("Kamusta")
        assert loader_calls == 0
        assert rendered_text == [b"How are you?"]

    def test_speak_returns_true_without_running_piper_when_already_stopped(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")
        called = False

        def fail_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            nonlocal called
            called = True
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            nest_say_loader=lambda: None,
            runner=fail_runner,
            which=lambda name: str(fake_bin) if name == "piper" else None,
        )
        assert speaker.speak("First. Second.", should_stop=lambda: True) is True
        assert called is False

    def test_pipelined_interruption_does_not_wait_for_blocked_sentence_render(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")
        release = threading.Event()
        second_started = threading.Event()

        def slow_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            out = Path(argv[argv.index("--output_file") + 1])
            if out.name == "p1.wav":
                second_started.set()
                release.wait(timeout=5.0)
            _write_fake_wav(out)
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        class _WaitInterruptBackend(FakeAudioBackend):
            def play_interruptible(
                self,
                path: str,
                *,
                volume: float = 1.0,
                raw: bool = True,
                should_stop: object = None,
                poll_interval: float = 0.05,
                timeout: float = 120.0,
            ) -> tuple[int, bool]:
                second_started.wait(timeout=1.0)
                return -15, True

        speaker = Speaker(
            replace(tmp_settings, sentence_gap=0.0),
            _WaitInterruptBackend(),
            state,
            logger,
            nest_say_loader=lambda: None,
            runner=slow_runner,
            which=lambda name: str(fake_bin) if name == "piper" else None,
        )
        t0 = time.monotonic()
        try:
            interrupted = speaker.speak(
                "One. Two.",
                should_stop=lambda: False,
            )
            elapsed = time.monotonic() - t0
            assert interrupted is True
            assert elapsed < 0.5
        finally:
            release.set()

    def test_darwin_say_fallback_interrupts_when_should_stop_fires(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        polls = 0

        class _StubSayProc(PlaybackProcess):
            def __init__(self) -> None:
                self._rc: int | None = None
                self.terminated = False

            @property
            def returncode(self) -> int | None:
                return self._rc

            def poll(self) -> int | None:
                nonlocal polls
                polls += 1
                return self._rc

            def wait(self, timeout: float | None = None) -> int:
                return self._rc or -15

            def terminate(self) -> None:
                self.terminated = True
                self._rc = -15

        proc = _StubSayProc()

        speaker = Speaker(
            tmp_settings,
            DarwinBackend(),
            state,
            logger,
            nest_say_loader=lambda: None,
            popen=lambda argv, **kwargs: proc,
            which=lambda name: "/usr/bin/say" if name == "say" else None,
        )
        assert speaker.speak("Long spoken sentence", should_stop=lambda: polls >= 2) is True
        assert proc.terminated is True

    def test_translate_cmd_with_nest_say_fallback_translates_only_once(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        settings = replace(tmp_settings, translate_cmd="tr-cli {text}")
        media_dir = settings.state_dir / "media"
        nest = _FakeNestSay(media_dir, tagalog=True)
        tr_calls: list[str] = []

        def text_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            tr_calls.append(argv[1])
            return subprocess.CompletedProcess(argv, 0, "Already translated.", "")

        speaker = Speaker(
            settings,
            FakeAudioBackend(),
            state,
            logger,
            nest_say_loader=lambda: nest,
            text_runner=text_runner,
            which=lambda _: None,  # force nest_say fallback
        )
        speaker.speak("Kamusta ka")
        assert tr_calls == ["Kamusta ka"]
        assert nest.translated == []
        assert nest.tts_inputs == ["Already translated."]


class _FakeWarmPipeStream:
    def __init__(self, on_line: object) -> None:
        self._buf = bytearray()
        self._on_line = on_line
        self.closed = False
        self.lines_out: list[bytes] = []

    def write(self, data: bytes, /) -> int:
        self._buf.extend(data)
        return len(data)

    def flush(self) -> None:
        while b"\n" in self._buf:
            idx = self._buf.index(b"\n")
            line = bytes(self._buf[: idx + 1])
            del self._buf[: idx + 1]
            if callable(self._on_line):
                resp = self._on_line(line)
                if isinstance(resp, bytes):
                    self.lines_out.append(resp)

    def close(self) -> None:
        self.closed = True


class _FakeWarmStdout:
    def __init__(self, queue: list[bytes]) -> None:
        self._queue = queue

    def readline(self) -> bytes:
        if not self._queue:
            return b""
        return self._queue.pop(0)


class _FakeWarmProc:
    def __init__(self, on_request: object) -> None:
        self._stdout_q: list[bytes] = []
        self._stdin = _FakeWarmPipeStream(
            lambda line: on_request(line, self._stdout_q) if callable(on_request) else None
        )
        self._stdout = _FakeWarmStdout(self._stdout_q)
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    @property
    def stdin(self) -> _FakeWarmPipeStream:
        return self._stdin

    @property
    def stdout(self) -> _FakeWarmStdout:
        return self._stdout

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return 0 if self.returncode is None else self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class TestWarmPiperWorker:
    def test_warm_worker_reuses_single_process_and_moves_stdout_wav(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")

        spawned: list[tuple[list[str], _FakeWarmProc]] = []
        requests: list[str] = []

        def fake_popen(argv: list[str]) -> _WarmPiperProcProto:
            def on_req(line: bytes, out_q: list[bytes]) -> None:
                payload = json.loads(line.decode("utf-8"))
                requests.append(str(payload["text"]))
                if len(requests) == 1:
                    # Simulate writing directly to output_file.
                    target = Path(str(payload["output_file"]))
                    _write_fake_wav(target)
                    out_q.append((str(target) + "\n").encode("utf-8"))
                else:
                    # Simulate older piper printing path into --output_dir instead.
                    alt = tmp_settings.state_dir / "warm_piper" / "alt.wav"
                    _write_fake_wav(alt)
                    out_q.append((str(alt) + "\n").encode("utf-8"))

            proc = _FakeWarmProc(on_req)
            spawned.append((argv, proc))
            return proc

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            runner=lambda *a, **k: pytest.fail("one-shot runner should not execute"),
            piper_popen=fake_popen,
            which=lambda _: str(fake_bin),
        )
        assert speaker.warm() is True
        wav1 = tmp_settings.state_dir / "w1.wav"
        wav2 = tmp_settings.state_dir / "w2.wav"
        assert speaker.piper_wav("First phrase", wav1) is True
        assert speaker.piper_wav("Second phrase", wav2) is True
        assert wav1.exists() and wav2.exists()
        assert len(spawned) == 1
        assert "--json-input" in spawned[0][0]
        assert requests == ["First phrase", "Second phrase"]
        speaker.close()
        assert spawned[0][1].terminated is True

    def test_incompatible_warm_worker_disables_cleanly_and_falls_back_to_oneshot(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")

        popens = 0
        oneshot_calls = 0

        def bad_popen(argv: list[str]) -> _WarmPiperProcProto:
            nonlocal popens
            popens += 1
            return _FakeWarmProc(lambda _line, _q: None)  # immediate EOF

        def ok_runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            nonlocal oneshot_calls
            oneshot_calls += 1
            _write_fake_wav(Path(argv[argv.index("--output_file") + 1]))
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            runner=ok_runner,
            piper_popen=bad_popen,
            which=lambda _: str(fake_bin),
        )
        assert speaker.piper_wav("One", tmp_settings.state_dir / "a.wav") is True
        assert speaker.piper_wav("Two", tmp_settings.state_dir / "b.wav") is True
        assert popens == 1  # disabled after first failure
        assert oneshot_calls == 2
        assert any("warm piper unavailable" in msg for _, msg in logger.recent_entries())

    def test_warm_worker_recovers_once_after_prior_success(
        self,
        tmp_settings: Settings,
        state: LoopState,
        logger: VoiceLogger,
    ) -> None:
        fake_bin = tmp_settings.repo_dir / "piper"
        fake_bin.write_text("", encoding="utf-8")
        tmp_settings.piper_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_settings.piper_model_path.write_bytes(b"onnx")

        popens = 0
        fail_next = False

        def flaky_popen(argv: list[str]) -> _WarmPiperProcProto:
            nonlocal popens
            popens += 1

            def on_req(line: bytes, out_q: list[bytes]) -> None:
                nonlocal fail_next
                if fail_next:
                    fail_next = False
                    return  # EOF triggers single restart
                payload = json.loads(line.decode("utf-8"))
                target = Path(str(payload["output_file"]))
                _write_fake_wav(target)
                out_q.append((str(target) + "\n").encode("utf-8"))

            return _FakeWarmProc(on_req)

        speaker = Speaker(
            tmp_settings,
            FakeAudioBackend(),
            state,
            logger,
            runner=lambda *a, **k: pytest.fail("should recover without one-shot fallback"),
            piper_popen=flaky_popen,
            which=lambda _: str(fake_bin),
        )
        assert speaker.piper_wav("Initial ok", tmp_settings.state_dir / "o1.wav") is True
        fail_next = True
        assert speaker.piper_wav("After restart", tmp_settings.state_dir / "o2.wav") is True
        assert popens == 2
        speaker.close()
