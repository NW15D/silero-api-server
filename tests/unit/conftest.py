# Shared pytest fixtures for silero-api-server.
#
# The real package imports torch / torch.package / torchaudio at module import
# time and downloads the model from the network.  Tests must not touch either
# GPU weights or the internet, so lightweight stubs are installed into
# sys.modules *before* silero_api_server is imported.
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import pytest


class FakeModel:
    """Minimal stand-in for the pickled Silero model."""

    instances = []

    def __init__(self):
        self.speakers = {"baya", "aidar", "ksenia"}
        self.calls = []
        self.generated_paths = []
        FakeModel.instances.append(self)

    def to(self, device):
        return self

    def save_wav(self, text, speaker, sample_rate, **kwargs):
        """Write a tiny valid wav into a unique dir outside CWD and return its path."""
        from pydub import AudioSegment

        self.calls.append(
            {"text": text, "speaker": speaker, "sample_rate": sample_rate}
        )
        out_dir = tempfile.mkdtemp(prefix="fake_silero_model_")
        out_path = Path(out_dir) / "generated.wav"
        AudioSegment.silent(duration=100, frame_rate=sample_rate).export(
            str(out_path), format="wav"
        )
        self.generated_paths.append(out_path)
        return str(out_path)


class _FakeDevice:
    def __init__(self, name):
        self.type = name

    def __repr__(self):  # pragma: no cover - debug helper
        return f"device(type='{self.type}')"


def _noop(*args, **kwargs):
    return None


def _install_torch_stubs():
    # torch
    torch = types.ModuleType("torch")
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


@pytest.fixture
def langs_cache(tmp_path, monkeypatch):
    """Run in an isolated CWD with a cached langs.json and no network access."""
    monkeypatch.chdir(tmp_path)
    cache = {"v5_ru.pt": "https://example.invalid/models/tts/v5_ru.pt"}
    (tmp_path / "langs.json").write_text(json.dumps(cache), encoding="utf-8")
    return cache


@pytest.fixture
def no_network(monkeypatch):
    """Make any accidental requests.get fail loudly instead of hitting the net."""
    import requests

    def _boom(*args, **kwargs):
        raise requests.ConnectionError("network disabled in tests")

    monkeypatch.setattr(requests, "get", _boom)


@pytest.fixture
def service(tmp_path, monkeypatch, no_network):
    """Construct SileroTtsService offline, with FakeModel and identity morphology."""
    from silero_api_server import tts as tts_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "langs.json").write_text(
        json.dumps({"v5_ru.pt": "https://example.invalid/models/tts/v5_ru.pt"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        tts_mod, "apply_morphology", lambda text, lang_code="ru": text
    )

    model = FakeModel()

    class _Importer:
        def __init__(self, model_file):
            self.model_file = str(model_file)

        def load_pickle(self, package_name, resource_name):
            return model

    monkeypatch.setattr(tts_mod.torch.package, "PackageImporter", _Importer)
    svc = tts_mod.SileroTtsService(str(tmp_path / "samples"))
    svc.fake_model = model
    return svc


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("SILERO_API_KEY", raising=False)
    """TestClient for silero_api_server.server built on the torch stubs.

    The module-level SileroTtsService reads langs.json / potentially triggers
    sample generation at import, so the network and morphology are neutralised
    before the module is imported.
    """
    import importlib
    import requests

    from silero_api_server import tts as tts_mod

    def _boom(*args, **kwargs):
        raise requests.ConnectionError("network disabled in tests")

    monkeypatch.setattr(requests, "get", _boom)
    monkeypatch.setattr(
        tts_mod, "apply_morphology", lambda text, lang_code="ru": text
    )
    monkeypatch.setattr(
        tts_mod.SileroTtsService,
        "list_languages",
        lambda self: {"v5_ru.pt": "https://example.invalid/models/tts/v5_ru.pt"},
    )
    # Import-time sample generation would write into the source tree; skip it.
    monkeypatch.setattr(
        tts_mod.SileroTtsService, "generate_samples", lambda self: None
    )

    cwd_before = os.getcwd()
    monkeypatch.chdir(tmp_path)
    server_mod = importlib.import_module("silero_api_server.server")
    os.chdir(cwd_before)
    globals()["server"] = server_mod

    from fastapi.testclient import TestClient

    with TestClient(server_mod.app) as test_client:
        test_client.server_module = server_mod
        yield test_client
