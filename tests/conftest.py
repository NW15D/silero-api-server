import os
import pathlib
import struct
import sys
import tempfile
import wave

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# server.py mounts the package "samples" directory and, when empty, calls
# generate_samples(); make sure the directory exists before importing it.
__samples_dir = ROOT / "silero_api_server" / "samples"
__samples_dir.mkdir(exist_ok=True)
(ROOT / "silero_api_server" / "sessions").mkdir(exist_ok=True)

import silero_api_server.tts as tts_module


class FakeModel:
    """Minimal stand-in for the Silero TTS model (no torch package load)."""

    def __init__(self, speakers=("baya", "xenia", "eugene")):
        self.speakers = list(speakers)
        self.save_wav_calls = []
        self.apply_tts_calls = []

    def reset(self):
        self.save_wav_calls.clear()
        self.apply_tts_calls.clear()

    @staticmethod
    def _write_wav(path, sample_rate=48000, n_frames=240):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(struct.pack("<" + "h" * n_frames, *([0] * n_frames)))

    def save_wav(self, text=None, ssml_text=None, speaker="xenia",
                 audio_path="", sample_rate=48000):
        self.save_wav_calls.append({
            "text": text,
            "ssml_text": ssml_text,
            "speaker": speaker,
            "audio_path": audio_path,
            "sample_rate": sample_rate,
        })
        self.apply_tts(text=text, ssml_text=ssml_text, speaker=speaker,
                       sample_rate=sample_rate)
        if not audio_path:
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            audio_path = path
        self._write_wav(audio_path, sample_rate)
        return audio_path

    def apply_tts(self, text=None, ssml_text=None, speaker="xenia",
                  sample_rate=48000, **kwargs):
        self.apply_tts_calls.append({
            "text": text,
            "ssml_text": ssml_text,
            "speaker": speaker,
            "sample_rate": sample_rate,
        })
        return None


class TestSileroTtsService(tts_module.SileroTtsService):
    """SileroTtsService without the heavyweight __init__ (no torch load)."""

    def __init__(self, sample_path=None, model_id="v5_ru.pt"):
        self.sample_text = "test"
        self.sample_path = pathlib.Path(sample_path or (ROOT / "silero_api_server" / "samples"))
        self.sessions_path = None
        self.current_model = model_id
        self.device = None
        self.sample_rate = 48000
        self.max_char_length = 600
        self.langs = {"v5_ru.pt": "https://example.invalid/v5_ru.pt"}
        self.model = FakeModel()

    def generate_samples(self):
        pass

    def load_model(self, model_id="v5_ru.pt"):
        # No real model load/download in unit tests: keep FakeModel.
        if model_id not in self.langs:
            raise Exception(f"{model_id} not in {list(self.langs.keys())}")
        self.current_model = model_id


# Patch the class before server.py imports it and instantiates the module-level
# tts_service.
tts_module.SileroTtsService = TestSileroTtsService

import silero_api_server.server as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def model():
    m = server.tts_service.model
    m.reset()
    return m


@pytest.fixture()
def client(model, monkeypatch):
    """Fresh TestClient with auth env reset per test."""
    monkeypatch.delenv("SILERO_API_KEY", raising=False)
    server.tts_service.sessions_path = None
    return TestClient(server.app)
