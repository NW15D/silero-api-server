import json
import os
import pathlib
import struct
import threading
import sys
import tempfile
import wave

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# server.py mounts the package "samples" directory and, when empty, calls
# generate_samples(); make sure the directory exists before importing it.
__samples_dir = ROOT / "silero_api_server" / "samples"
__samples_dir.mkdir(exist_ok=True)
(ROOT / "silero_api_server" / "sessions").mkdir(exist_ok=True)

import types
from pathlib import Path as _Path
_noop = lambda *a, **k: None
def _install_torch_stubs():
    # torch
    torch = types.ModuleType("torch")
    class _FakeDevice:
        def __init__(self, name):
            self.type = name
        def __repr__(self):
            return f"device(type='{self.type}')"
    torch.device = lambda name="cpu": _FakeDevice(name)
    torch.set_num_threads = _noop

    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    torch.cuda = cuda
    sys.modules["torch.cuda"] = cuda

    hub = types.ModuleType("torch.hub")
    hub.download_url_to_file = _noop
    torch.hub = hub
    sys.modules["torch.hub"] = hub

    package = types.ModuleType("torch.package")

    class PackageImporter:
        def __init__(self, model_file):
            self.model_file = str(model_file)

        def load_pickle(self, package_name, resource_name):
            # Share a single FakeModel per importer; tests may replace this
            # class through monkeypatch.
            if not hasattr(self, "_model"):
                self._model = FakeModel()
            return self._model

    package.PackageImporter = PackageImporter
    torch.package = package
    sys.modules["torch.package"] = package
    sys.modules["torch"] = torch

    # torchaudio
    torchaudio = types.ModuleType("torchaudio")
    torchaudio.set_audio_backend = _noop
    sys.modules["torchaudio"] = torchaudio


_install_torch_stubs()



import silero_api_server.tts as tts_module
# No class-level monkeypatching here (it would leak into tests/unit).
# Instead: langs.json cache prevents network; a pre-made sample wav prevents
# generate_samples() running at import.
_langs_cache = ROOT / "silero_api_server" / "langs.json"
if not _langs_cache.exists():
    _langs_cache.write_text(json.dumps({"v5_ru.pt": "https://example.invalid/v5_ru.pt"}))
_samples = ROOT / "silero_api_server" / "samples"
if not any(_samples.iterdir()):
    from pydub import AudioSegment
    AudioSegment.silent(duration=100, frame_rate=48000).export(str(_samples / "baya.wav"), format="wav")



class FakeModel:
    """Minimal stand-in for the Silero TTS model (no torch package load)."""

    def __init__(self, speakers=("baya", "xenia", "eugene")):
        self.speakers = list(speakers)
        self.save_wav_calls = []
        self.apply_tts_calls = []

    def reset(self):
        self.save_wav_calls.clear()
        self.apply_tts_calls.clear()

    def to(self, device):
        return self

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
        self._lock = threading.Lock()
        self._models = {model_id: self.model}

    def generate_samples(self):
        pass

    def load_model(self, model_id="v5_ru.pt"):
        # No real model load/download in unit tests: keep FakeModel.
        if model_id not in self.langs:
            raise Exception(f"{model_id} not in {list(self.langs.keys())}")
        self.current_model = model_id


# NOTE: do NOT patch tts_module.SileroTtsService globally: unit tests
# (tests/unit) need the real class contract (_lock/_models). The client
# fixture swaps the instance instead.

import silero_api_server.server as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def model():
    _orig = server.tts_service
    svc = TestSileroTtsService(sample_path=ROOT / "silero_api_server" / "samples")
    server.tts_service = svc
    m = svc.model
    m.reset()
    yield m
    server.tts_service = _orig


@pytest.fixture()
def client(model, monkeypatch):
    """Fresh TestClient with auth env reset per test."""
    monkeypatch.delenv("SILERO_API_KEY", raising=False)
    server.tts_service.sessions_path = None
    return TestClient(server.app)


@pytest.fixture()
def model2():
    return None
