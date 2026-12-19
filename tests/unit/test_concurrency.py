import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from silero_api_server import tts as tts_mod
from silero_api_server.tts import SileroTtsService


class _TrackingModel:
    """Fake model that records overlap between concurrent save_wav calls."""

    def __init__(self):
        self.speakers = {"baya", "aidar", "ksenia"}
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def to(self, device):
        return self

    def save_wav(self, text, speaker, sample_rate, **kwargs):
        from pydub import AudioSegment
        import tempfile

        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append((speaker, text))
            time.sleep(0.05)
            out_dir = tempfile.mkdtemp(prefix="fake_silero_model_")
            out_path = Path(out_dir) / "generated.wav"
            AudioSegment.silent(duration=100, frame_rate=sample_rate).export(
                str(out_path), format="wav"
            )
            return str(out_path)
        finally:
            with self._guard:
                self.active -= 1


# ------------------------------------------------------------------ locking
def test_service_has_threading_lock(service):
    assert isinstance(service._lock, type(threading.Lock()))


def test_parallel_generate_is_serialized(service, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _TrackingModel()
    service.model = model
    service.fake_model = model
    service._models[service.current_model] = model

    errors = []
    results = []

    def worker(i):
        try:
            results.append(service.generate("baya", f"Привет {i}"))
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 2
    assert all(Path(p).is_file() for p in results)
    assert len(model.calls) == 2
    assert model.max_active == 1, "model.save_wav must never run concurrently"


# ---------------------------------------------------------------------- LRU
def _make_service(tmp_path, monkeypatch, langs):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "langs.json").write_text(json.dumps(langs), encoding="utf-8")
    monkeypatch.setattr(
        tts_mod, "apply_morphology", lambda text, lang_code="ru": text
    )

    imports = []

    class _CountingImporter:
        def __init__(self, model_file):
            self.model_file = str(model_file)
            imports.append(self.model_file)

        def load_pickle(self, package_name, resource_name):
            m = _TrackingModel()
            m.speakers = {"baya"}
            return m

    monkeypatch.setattr(tts_mod.torch.package, "PackageImporter", _CountingImporter)
    svc = SileroTtsService(str(tmp_path / "samples"))
    return svc, imports


def test_lru_cache_reuses_model_and_evicts_oldest(tmp_path, monkeypatch):
    langs = {
        "v5_ru.pt": "https://example.invalid/v5_ru.pt",
        "v5_en.pt": "https://example.invalid/v5_en.pt",
        "v5_ua.pt": "https://example.invalid/v5_ua.pt",
    }
    svc, imports = _make_service(tmp_path, monkeypatch, langs)
    assert svc.model_cache_size == 2
    assert len(imports) == 1  # __init__ loads v5_ru.pt

    svc.load_model("v5_en.pt")
    assert len(imports) == 2
    assert list(svc._models.keys()) == ["v5_ru.pt", "v5_en.pt"]

    ru_model = svc._models["v5_ru.pt"]
    svc.load_model("v5_ru.pt")
    assert len(imports) == 2, "cached model must not be re-imported"
    assert svc.current_model == "v5_ru.pt"
    assert svc.model is ru_model
    assert list(svc._models.keys()) == ["v5_en.pt", "v5_ru.pt"]

    # Third model exceeds cap=2 -> evict least-recently-used (v5_en.pt).
    svc.load_model("v5_ua.pt")
    assert len(imports) == 3
    assert len(svc._models) == 2
    assert "v5_en.pt" not in svc._models
    assert "v5_ru.pt" in svc._models
    assert "v5_ua.pt" in svc._models
    assert svc.current_model == "v5_ua.pt"


def test_lru_eviction_calls_cuda_empty_cache(tmp_path, monkeypatch):
    langs = {
        "v5_ru.pt": "https://example.invalid/v5_ru.pt",
        "v5_en.pt": "https://example.invalid/v5_en.pt",
        "v5_ua.pt": "https://example.invalid/v5_ua.pt",
    }
    svc, _ = _make_service(tmp_path, monkeypatch, langs)
    calls = []
    monkeypatch.setattr(tts_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        tts_mod.torch.cuda, "empty_cache", lambda: calls.append(True), raising=False
    )

    svc.load_model("v5_en.pt")
    assert calls == [], "no eviction while within cache capacity"
    svc.load_model("v5_ua.pt")
    assert calls == [True], "eviction must call torch.cuda.empty_cache()"


# ------------------------------------------------------------------ Wyoming
class _StubTts:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.calls = []
        self.cleanups = []

    def generate(self, speaker, text, session=""):
        from pydub import AudioSegment

        self.calls.append((speaker, text))
        out_dir = self.tmp_path / f"stub_{len(self.calls)}"
        out_dir.mkdir()
        out_path = out_dir / "output.wav"
        AudioSegment.silent(duration=100, frame_rate=22050).export(
            str(out_path), format="wav"
        )
        return out_path

    def cleanup(self, audio_path):
        self.cleanups.append(Path(audio_path))
        import shutil

        shutil.rmtree(Path(audio_path).parent, ignore_errors=True)


def test_wyoming_synthesize_without_voice_uses_default(tmp_path):
    from wyoming.audio import AudioStart, AudioChunk, AudioStop
    from wyoming.tts import Synthesize
    from silero_api_server.wyoming_server import SileroWyomingHandler

    stub = _StubTts(tmp_path)
    handler = SileroWyomingHandler(stub, None, None)
    written = []

    async def fake_write_event(event):
        written.append(event)

    handler.write_event = fake_write_event

    event = Synthesize(text="x", voice=None).event()
    result = asyncio.run(handler.handle_event(event))

    assert result is False
    assert stub.calls == [("baya", "x")], "voice=None must fall back to 'baya'"
    types = [e.type for e in written]
    assert types[0] == AudioStart(rate=22050, width=2, channels=1).event().type
    assert types[-1] == AudioStop().event().type
    assert any(AudioChunk.is_type(t) for t in types)
    assert len(stub.cleanups) == 1
    assert not stub.cleanups[0].exists(), "temp dir must be removed after synthesis"
