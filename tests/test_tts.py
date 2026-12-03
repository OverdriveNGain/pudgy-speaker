"""Tests for Piper TTS synthesis and nest_say Tagalog/DeepSeek fallback."""
from __future__ import annotations

import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from pudgy.backends import DarwinBackend
from pudgy.config import Phase, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState
from pudgy.tts import NestSayProto, Speaker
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
