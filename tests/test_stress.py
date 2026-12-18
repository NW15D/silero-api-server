"""Unit tests for stress-mark handling (issue #4).

All tests are 'unit' unless named test_live_* (require the real ruaccent
models; skipped unless SILERO_LIVE_TESTS=1).
"""

import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from silero_api_server import stress  # noqa: E402


def fake_accentizer(text: str) -> str:
    """Deterministic stand-in: put '+' before the first vowel of every
    word that does not already carry one. Sentence context ignored."""
    vowels = "аеиоуэыюяёАЕИОУЭЫЮЯЁ"

    def _word(match: str) -> str:
        word = match.group(0)
        if "+" in word:
            return word
        for i, ch in enumerate(word):
            if ch in vowels:
                return word[:i] + "+" + word[i:]
        return word

    import re

    return re.sub(r"[^\s]+", _word, text)


@pytest.fixture(autouse=True)
def isolated_loader_state(monkeypatch):
    """Each test starts with a clean loader cache and restores env."""
    stress.reset_loader_state()
    yield
    stress.reset_loader_state()


@pytest.fixture
def with_fake_accentizer():
    stress._loaded = True
    stress._accentizer = fake_accentizer


def use_broken_ruaccent(monkeypatch):
    """Simulate 'ruaccent installed but useless' -> import failure path."""
    broken = types.ModuleType("ruaccent")  # no add_accents, no RUAccent
    monkeypatch.setitem(sys.modules, "ruaccent", broken)


def test_default_mode_is_ruaccent(monkeypatch):
    monkeypatch.delenv("STRESS_LIB", raising=False)
    assert stress.get_stress_mode() == "ruaccent"


def test_mode_off_passthrough(monkeypatch):
    monkeypatch.setenv("STRESS_LIB", "off")
    assert stress.get_stress_mode() == "off"
    assert stress.apply_auto_stress("замок") == "замок"


def test_mode_unknown_falls_back_to_off(monkeypatch):
    monkeypatch.setenv("STRESS_LIB", "silero-stress")
    assert stress.get_stress_mode() == "off"
    assert stress.apply_auto_stress("замок") == "замок"


def test_mode_case_insensitive(monkeypatch):
    monkeypatch.setenv("STRESS_LIB", "RuAccent")
    assert stress.get_stress_mode() == "ruaccent"


def test_manual_plus_passthrough(monkeypatch, with_fake_accentizer):
    monkeypatch.setenv("STRESS_LIB", "ruaccent")
    # '+'-marked words survive untouched; the rest gets auto-stress.
    out = stress.apply_auto_stress("зам+ок и за+мок и замок")
    assert "зам+ок" in out
    assert "за+мок" in out
    # third word (no manual mark) received a fake auto-stress
    assert "з+амок" in out


def test_manual_plus_not_double_stressed(monkeypatch, with_fake_accentizer):
    monkeypatch.setenv("STRESS_LIB", "ruaccent")
    out = stress.apply_auto_stress("мол+ода")
    assert out.count("+") == 1
    assert "мол+ода" in out


def test_missing_library_degrades_gracefully(monkeypatch):
    monkeypatch.setenv("STRESS_LIB", "ruaccent")
    use_broken_ruaccent(monkeypatch)
    assert stress.apply_auto_stress("Я вижу замок.") == "Я вижу замок."


def test_accentizer_exception_returns_original(monkeypatch):
    monkeypatch.setenv("STRESS_LIB", "ruaccent")

    def boom(text):
        raise RuntimeError("model crashed")

    stress._loaded = True
    stress._accentizer = boom
    assert stress.apply_auto_stress("замок") == "замок"


def test_empty_text():
    assert stress.apply_auto_stress("") == ""


def test_libraries_loaded_once(monkeypatch, with_fake_accentizer):
    """Lazy loader caches the accentizer: subsequent calls reuse it."""
    monkeypatch.setenv("STRESS_LIB", "ruaccent")
    calls = []

    def counting(text):
        calls.append(text)
        return fake_accentizer(text)

    stress._accentizer = counting
    stress.apply_auto_stress("раз")
    stress.apply_auto_stress("два")
    assert len(calls) == 2  # still applied per request, but no re-import
    assert stress._loaded is True


def test_concurrent_first_load_is_once(monkeypatch):
    """Blocker fix (qmax review): thread-safe lazy load.

    N threads hit apply_auto_stress before the cache is warm; the
    initializer must run exactly once and no thread may receive
    unstressed text (FastAPI sync endpoints run in a threadpool)."""
    import threading
    import time

    monkeypatch.setenv("STRESS_LIB", "ruaccent")
    calls = []
    barrier = threading.Barrier(8)

    def slow_init():
        calls.append(1)
        time.sleep(0.1)
        return fake_accentizer

    monkeypatch.setattr(stress, "_try_init_accentizer", slow_init)
    results = []

    def worker():
        barrier.wait()
        results.append(stress.apply_auto_stress("замок"))

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(calls) == 1
    assert len(results) == 8
    assert all("+" in r for r in results)


@pytest.mark.skipif(
    os.environ.get("SILERO_LIVE_TESTS") != "1",
    reason="set SILERO_LIVE_TESTS=1 to run against real ruaccent models",
)
def test_live_homograph_lock_vs_castle():
    out_lock = stress.apply_auto_stress("Он закрыл на ночь замок.", mode="ruaccent")
    assert "зам+ок" in out_lock
    out_castle = stress.apply_auto_stress(
        "Мы гуляли вокруг старинного замка.", mode="ruaccent"
    )
    assert "з+амка" in out_castle


@pytest.mark.skipif(
    os.environ.get("SILERO_LIVE_TESTS") != "1",
    reason="set SILERO_LIVE_TESTS=1 to run against real ruaccent models",
)
def test_live_manual_plus_preserved():
    out = stress.apply_auto_stress("Поставь зам+ок на дверь.", mode="ruaccent")
    assert "зам+ок" in out
    assert "зам++ок" not in out
