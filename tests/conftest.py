"""Shared hermetic test fixtures and fakes (no mic, no audio device, no network)."""
from __future__ import annotations

import array
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from pudgy.audio import AudioSource
from pudgy.backends import AudioBackend, CaptureProcess
from pudgy.config import ChimeDirection, Settings
from pudgy.logging import VoiceLogger
from pudgy.state import LoopState


def tone_bytes(seconds: float = 0.5, freq: int = 440, rate: int = 16000) -> bytes:
    """Synthetic s16le mono PCM tone."""
    n = int(rate * seconds)
    buf = array.array("h")
    for i in range(n):
        buf.append(int(12000 * math.sin(2 * math.pi * freq * i / rate)))
    if sys.byteorder == "big":
        buf.byteswap()
    return buf.tobytes()


class FakeStdout:
    """Stands in for capture stdout: serves fixed-size slices, then `b''`."""

    def __init__(self, data: bytes, chunk: int = 4000) -> None:
        self.data = data
        self.chunk = chunk
        self.pos = 0
        self.reads = 0

    def read(self, n: int = -1) -> bytes:
        self.reads += 1
        if self.pos >= len(self.data):
            time.sleep(0.01)
            return b""
        limit = len(self.data) if n < 0 else n
        size = min(self.chunk, limit)
        out = self.data[self.pos : self.pos + size]
        self.pos += len(out)
        return out


class FakeProc:
    """Stand-in for subprocess.Popen capture process."""

    def __init__(self, stdout: FakeStdout | None) -> None:
        self._stdout = stdout
        self._returncode: int | None = None
        self.terminated = False

    @property
    def stdout(self) -> FakeStdout | None:
        return self._stdout

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def poll(self) -> int | None:
        if self._stdout is None:
            self._returncode = 1
        elif self._stdout.pos >= len(self._stdout.data):
            self._returncode = 0
        return self._returncode

    def terminate(self) -> None:
        self.terminated = True
        self._returncode = -15


class FakeAudioBackend(AudioBackend):
    """In-memory AudioBackend that records play calls and serves a scripted CaptureProcess."""

    name: str = "fake"

    def __init__(self, proc: CaptureProcess | None = None, *, rc: int = 0) -> None:
        self._proc = proc or FakeProc(FakeStdout(b""))
        self._rc = rc
        self.play_calls: list[tuple[str, float, bool]] = []
        self.capture_count = 0

    def capture_proc(self) -> CaptureProcess:
        self.capture_count += 1
        return self._proc

    def play(self, path: str, volume: float = 1.0, raw: bool = True) -> int:
        self.play_calls.append((path, volume, raw))
        return self._rc

    def describe(self) -> str:
        return "fake backend"


class FakeChimePlayer:
    """ChimePlayerProto fake recording played directions."""

    def __init__(
        self,
        *,
        rc: int = 0,
        raises: Exception | None = None,
        on_play: Callable[[ChimeDirection], None] | None = None,
    ) -> None:
        self.rc = rc
        self.raises = raises
        self.on_play = on_play
        self.played: list[ChimeDirection] = []

    def play(self, direction: ChimeDirection = "up") -> int:
        self.played.append(direction)
        if self.on_play is not None:
            self.on_play(direction)
        if self.raises is not None:
            raise self.raises
        return self.rc


class FakeTranscriber:
    """Scripted Transcriber fake returning preconfigured transcripts."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses or [])
        self.warmed = False
        self.calls: list[tuple[int, bool]] = []

    def warm(self) -> None:
        self.warmed = True

    def transcribe(self, raw: bytes, *, fast: bool = False) -> str:
        self.calls.append((len(raw), fast))
        if not self._responses:
            return ""
        if len(self._responses) == 1:
            return self._responses[0]
        return self._responses.pop(0)


class ScriptedMic(AudioSource):
    """Scripted chunks followed by endless silence, matching live capture behavior."""

    def __init__(self, chunks: list[bytes], *, chunk_bytes: int = 4000) -> None:
        self._chunks = list(chunks)
        self._pos = 0
        self._silence = b"\x00" * chunk_bytes
        self.cursor = 0
        self.dead = False
        self.stopped = False
        self._started = time.monotonic()

    def mark(self) -> int:
        return self.cursor

    def next_chunks(self, cursor: int) -> list[tuple[int, bytes]]:
        if time.monotonic() - self._started > 10.0:
            raise AssertionError("ScriptedMic: capture loop did not terminate")
        data = self._chunks[self._pos] if self._pos < len(self._chunks) else self._silence
        self._pos += 1
        pair = (self.cursor, data)
        self.cursor += len(data)
        return [pair]

    def blob(self, start: int, end: int | None = None) -> bytes:
        return b""

    def wait(self, cursor: int, timeout: float = 0.25) -> None:
        time.sleep(0)

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    """Hermetic Settings isolated inside pytest's `tmp_path`."""
    state_dir = tmp_path / "state" / "voice"
    ws = tmp_path / "workspace"
    return Settings(
        repo_dir=tmp_path,
        state_dir=state_dir,
        workspace_dir=ws,
        log_path=state_dir / "listen.log",
        piper_model_path=state_dir / "piper" / "en_US-ryan-medium.onnx",
        notify_script_path=ws / "scripts" / "telegram_send.py",
        vad_enabled=False,
        turn_enabled=False,
    )


@pytest.fixture
def logger(tmp_settings: Settings) -> VoiceLogger:
    return VoiceLogger(tmp_settings.log_path, console=False)


@pytest.fixture
def state(tmp_settings: Settings) -> LoopState:
    return LoopState(agent=tmp_settings.agent_key)
