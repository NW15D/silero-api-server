"""Test fixtures for silero-api-server unit tests.

Heavy runtime deps (torch/torchaudio/model download) are stubbed BEFORE
`silero_api_server.server` is imported, so unit tests run without CUDA,
model weights or network. See tasks/silero-issues-gpro-review-2026-12-18.md (T0).
"""
import sys
import types
import wave
import tempfile
from pathlib import Path

import pytest


def _make_fake_tts_module() -> types.ModuleType:
    mod = types.ModuleType("silero_api_server.tts")

    class SileroTtsService:
        """Fake service mimicking the real contract used by server.py."""

        def __init__(self, sample_path, model_id="v5_ru.pt") -> None:
            self.sample_path = Path(sample_path)
            self.sessions_path = None
            self.current_model = model_id
            self.sample_rate = 48000
            self.max_char_length = 600
            self.langs = {"v5_ru.pt": {}}
            self.sample_text = ""
            self.load_model_calls = []

        # --- server.py entry points -------------------------------------
        def get_speakers(self):
            return ["aidar", "baya", "kseniya", "xenia"]

        def update_sample_text(self, text):
            self.sample_text = text or ""

        def generate_samples(self):
            return None

        def init_sessions_path(self, sessions_path="sessions"):
            # Intentionally does NOT validate here: validation lives in the
            # /tts/session endpoint (issue #10 / A6.2).
            self.sessions_path = Path(sessions_path) if sessions_path else None

        def load_model(self, model_id):
            self.load_model_calls.append(model_id)
            self.current_model = model_id

        def generate(self, speaker, text, session=None):
            # Write a tiny real wav so FileResponse works.
            path = Path(tempfile.gettempdir()) / f"fake-tts-{abs(hash((speaker, text))) % (10**9)}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(48000)
                wav.writeframes(b"\x00\x00" * 480)
            return path

    mod.SileroTtsService = SileroTtsService
    return mod


def _install_stubs():
    for name, attrs in (
        ("torch", {"device": lambda *a, **k: "cpu", "set_num_threads": lambda n: None,
                    "cuda": types.SimpleNamespace(is_available=lambda: False)}),
        ("torchaudio", {"set_audio_backend": lambda name: None}),
    ):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                mod = types.ModuleType(name)
                for k, v in attrs.items():
                    setattr(mod, k, v)
                sys.modules[name] = mod
    if "silero_api_server.tts" not in sys.modules:
        sys.modules["silero_api_server.tts"] = _make_fake_tts_module()


_install_stubs()

from fastapi.testclient import TestClient  # noqa: E402
from silero_api_server import server  # noqa: E402


@pytest.fixture()
def client(monkeypatch):
    """Fresh TestClient with auth env reset per test."""
    monkeypatch.delenv("SILERO_API_KEY", raising=False)
    server.tts_service.sessions_path = None
    return TestClient(server.app)
