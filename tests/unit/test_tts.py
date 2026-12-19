import json
import os
import tempfile
from pathlib import Path

import pytest
import requests

from silero_api_server.tts import SileroTtsService


class _Resp:
    def __init__(self, text="", status_code=200):
        self.text = text
        self.status_code = status_code

    @property
    def ok(self):
        return 200 <= self.status_code < 400


# ---------------------------------------------------------------- list_languages
def test_list_languages_falls_back_to_cache_on_http_500(
    tmp_path, monkeypatch, langs_cache
):
    import silero_api_server.tts as tts_mod

    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Resp(text="", status_code=500)

    monkeypatch.setattr(tts_mod.requests, "get", fake_get)
    # Pretend the cache appeared only after the first existence check, so the
    # remote fetch is attempted and the 500 triggers the fallback branch.
    real_path = tts_mod.Path
    state = {"first": True}

    class _LateCachePath(type(real_path())):
        def exists(self):
            if self.name == "langs.json" and state["first"]:
                state["first"] = False
                return False
            return super().exists()

    monkeypatch.setattr(tts_mod, "Path", _LateCachePath)

    svc = SileroTtsService(str(tmp_path / "samples"))

    assert svc.langs == langs_cache
    assert calls, "remote fetch must be attempted before falling back to cache"


def test_list_languages_raises_runtime_error_without_cache(
    tmp_path, monkeypatch
):
    import silero_api_server.tts as tts_mod

    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / "langs.json").exists()

    def fake_get(url, **kwargs):
        return _Resp(text="", status_code=500)

    monkeypatch.setattr(tts_mod.requests, "get", fake_get)

    with pytest.raises(RuntimeError):
        SileroTtsService(str(tmp_path / "samples"))


def test_list_languages_passes_timeout_10(tmp_path, monkeypatch):
    import silero_api_server.tts as tts_mod

    monkeypatch.chdir(tmp_path)
    assert not (tmp_path / "langs.json").exists()

    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if url.rstrip("/").endswith("/tts"):
            return _Resp(text='<a href="ru">ru</a>', status_code=200)
        return _Resp(text='<a href="v5_ru.pt">v5_ru.pt</a>', status_code=200)

    monkeypatch.setattr(tts_mod.requests, "get", fake_get)

    result = SileroTtsService(str(tmp_path / "samples")).langs

    assert "v5_ru.pt" in result
    assert len(calls) == 2
    for url, kwargs in calls:
        assert kwargs.get("timeout") == 10, f"no timeout=10 for {url}: {kwargs}"


# --------------------------------------------------------------------- generate
def test_generate_writes_inside_temp_dir_not_cwd(tmp_path, monkeypatch, service):
    monkeypatch.chdir(tmp_path)
    before = set(os.listdir(tmp_path))

    out = service.generate("baya", "Привет")

    out_path = Path(out)
    assert out_path.is_file()
    assert out_path.parent != tmp_path
    assert Path(tempfile.gettempdir()) in out_path.resolve().parents
    assert set(os.listdir(tmp_path)) == before, "no files may be left in CWD"
    assert service.fake_model.calls[-1]["speaker"] == "baya"


def test_default_sample_rate_is_48000(service):
    assert service.sample_rate == 48000


# --------------------------------------------------------------- server cleanup
def test_tts_generate_endpoint_cleans_temp_dir(client, monkeypatch):
    import tempfile as tempfile_mod

    created_dirs = []
    real_mkdtemp = tempfile_mod.mkdtemp

    def tracking_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        # FakeModel also uses mkdtemp for its fake source file; only track the
        # temp dirs owned by SileroTtsService.generate().
        if not Path(path).name.startswith("fake_silero_model_"):
            created_dirs.append(Path(path))
        return path

    monkeypatch.setattr(tempfile_mod, "mkdtemp", tracking_mkdtemp)

    resp = client.post(
        "/tts/generate", json={"speaker": "baya", "text": "Привет"}
    )
    assert resp.status_code == 200
    assert resp.content[:4] == b"RIFF"
    assert resp.headers["content-type"].startswith("audio/")

    assert created_dirs, "generate() must create its own temp dir"
    for d in created_dirs:
        assert not d.exists(), f"temp dir must be removed after response: {d}"
