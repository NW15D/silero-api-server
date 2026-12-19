"""Security tests for issue #10 (oc/silero-api-server):
optional API key on mutating endpoints, /tts/session path validation,
/tts/generate length limit, CORS credentials. Acceptance A6.1–A6.3.
"""
import pathlib

import pytest

from conftest import server  # stubbed, fake tts service installed

MUTATING = [
    ("/tts/session", {"path": "s1"}),
    ("/tts/generate-samples", None),
    ("/tts/model", {"id": "v5_ru.pt"}),
]


# --- A6.1 optional API key -------------------------------------------------

def test_no_key_env_behaves_as_before(client, monkeypatch):
    """Without SILERO_API_KEY in env, endpoints work without Authorization (compat)."""
    r = client.post("/tts/session", json={"path": "s1"})
    assert r.status_code != 401
    r = client.post("/tts/generate-samples")
    assert r.status_code != 401
    r = client.post("/tts/model", json={"id": "v5_ru.pt"})
    assert r.status_code != 401


def test_key_env_requires_bearer(client, monkeypatch):
    monkeypatch.setenv("SILERO_API_KEY", "secret-test-key")
    for url, body in MUTATING:
        r = client.post(url, json=body)
        assert r.status_code == 401, f"{url} must 401 without Authorization"


def test_key_env_rejects_wrong_auth(client, monkeypatch):
    monkeypatch.setenv("SILERO_API_KEY", "secret-test-key")
    for url, body in MUTATING:
        r = client.post(url, json=body, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401, f"{url} must 401 with wrong key"
        r = client.post(url, json=body, headers={"Authorization": "secret-test-key"})
        assert r.status_code == 401, f"{url} must 401 without Bearer scheme"


def test_key_env_accepts_correct_bearer(client, monkeypatch):
    monkeypatch.setenv("SILERO_API_KEY", "secret-test-key")
    for url, body in MUTATING:
        r = client.post(url, json=body, headers={"Authorization": "Bearer secret-test-key"})
        assert r.status_code == 200, f"{url} must 200 with correct key, got {r.status_code}"


def test_key_env_non_ascii_token_rejected_401(client, monkeypatch):
    """F2 regression: non-ASCII bearer token must 401, not 500."""
    monkeypatch.setenv("SILERO_API_KEY", "secret-test-key")
    r = client.post("/tts/model", json={"id": "v5_ru.pt"},
                    headers={"Authorization": b"Bearer caf\xc3\xa9"})
    assert r.status_code == 401


def test_readonly_endpoints_unaffected_by_key(client, monkeypatch):
    monkeypatch.setenv("SILERO_API_KEY", "secret-test-key")
    assert client.get("/tts/speakers").status_code == 200
    assert client.get("/tts/model").status_code == 200


# --- A6.2 /tts/session path containment ------------------------------------

@pytest.mark.parametrize("bad", ["../evil", "sub/../../evil", "/tmp/outside-root",
                                  "..", "../../etc"])
def test_session_path_outside_root_rejected(client, monkeypatch, bad):
    """Traversal / absolute paths outside the sessions root → 400, no mkdir."""
    root = (pathlib.Path(server.module_path) / "sessions").resolve()
    r = client.post("/tts/session", json={"path": bad})
    assert r.status_code == 400, f"path {bad!r} must be rejected"
    assert not (root.parent / "evil").exists()
    assert not pathlib.Path("/tmp/outside-root").exists()


def test_session_path_inside_root_ok(client, monkeypatch, tmp_path):
    r = client.post("/tts/session", json={"path": "sess-abc"})
    assert r.status_code == 200
    assert server.tts_service.sessions_path is not None
    assert pathlib.Path(server.tts_service.sessions_path).name == "sess-abc"


# --- A6.3 /tts/generate length limit ----------------------------------------

def test_generate_text_too_long_rejected(client):
    r = client.post("/tts/generate", json={"speaker": "baya", "text": "а" * 4097})
    assert r.status_code == 400


def test_generate_text_at_limit_ok(client):
    r = client.post("/tts/generate", json={"speaker": "baya", "text": "тест " * 800})
    assert len("тест " * 800) <= 4096
    assert r.status_code == 200


# --- CORS: credentials off with wildcard origins -----------------------------

def test_cors_credentials_disabled(client):
    for mw in client.app.user_middleware:
        if mw.cls.__name__ == "CORSMiddleware":
            assert mw.kwargs.get("allow_credentials") is False
            assert mw.kwargs.get("allow_origins") == ["*"]
            return
    pytest.fail("CORSMiddleware not found")
