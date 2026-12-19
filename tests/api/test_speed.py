"""Unit tests for issue #2: speed parameter via ffmpeg atempo.

Run from repo root:  python -m pytest -q
No torch/fastapi required — speed.py is dependency-light by design, and
server/tts wiring is checked at source level (importing them loads torch
and downloads the model).
"""

import math
import re
import sys
import array
from pathlib import Path

import pytest
from pydub import AudioSegment

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from silero_api_server import speed as speed_mod  # noqa: E402
from silero_api_server.speed import (  # noqa: E402
    SPEED_RANGE_ERROR,
    apply_speed,
    validate_speed,
)


def make_sine(duration_ms: int, frame_rate: int = 48000,
              frequency: float = 220.0, amplitude: int = 12000) -> AudioSegment:
    """Mono 16-bit sine segment (deterministic, no numpy)."""
    n = int(frame_rate * duration_ms // 1000)
    a = array.array(
        "h",
        (int(amplitude * math.sin(2 * math.pi * frequency * i / frame_rate))
         for i in range(n)),
    )
    return AudioSegment(a.tobytes(), sample_width=2,
                        frame_rate=frame_rate, channels=1)


# ---------- validate_speed (unit) ----------

def test_validate_none_means_identity():
    assert validate_speed(None) == 1.0

def test_validate_one():
    assert validate_speed(1.0) == 1.0

@pytest.mark.parametrize("value", [0.5, 2.0, 1.25, 0.75, "1.5"])
def test_validate_in_range(value):
    assert validate_speed(value) == float(value)

@pytest.mark.parametrize("value", [0.49, 2.01, 0.0, -1.0, 4.0, 0.25,
                                   float("nan"), float("inf")])
def test_validate_out_of_range(value):
    with pytest.raises(ValueError, match=re.escape(SPEED_RANGE_ERROR)):
        validate_speed(value)

def test_validate_non_numeric():
    with pytest.raises(ValueError, match=re.escape(SPEED_RANGE_ERROR)):
        validate_speed("fast")


# ---------- apply_speed (unit, live ffmpeg) ----------

def test_apply_speed_identity_returns_same_object(tmp_path, monkeypatch):
    """speed=1.0/None must not invoke ffmpeg at all (issue #2)."""
    calls = []
    monkeypatch.setattr(speed_mod.subprocess, "run",
                        lambda *a, **k: calls.append(a))
    seg = make_sine(500)
    assert apply_speed(seg, 1.0) is seg
    assert apply_speed(seg, None) is seg
    assert calls == []

@pytest.mark.parametrize("factor,expected_ms", [
    (2.0, 1000),    # upper bound
    (0.5, 4000),    # lower bound (slowdown — impossible with pydub.effects.speedup)
    (1.5, 1333),    # exact non-integer factor
    (0.75, 2667),
])
def test_apply_speed_exact_duration(factor, expected_ms):
    seg = make_sine(2000)
    out = apply_speed(seg, factor)
    assert abs(len(out) - expected_ms) <= 40, (
        f"speed={factor}: expected ~{expected_ms}ms, got {len(out)}ms")

def test_apply_speed_preserves_format():
    seg = make_sine(1000, frame_rate=48000)
    out = apply_speed(seg, 1.5)
    assert out.frame_rate == seg.frame_rate
    assert out.channels == seg.channels
    assert out.sample_width == seg.sample_width

def test_apply_speed_invalid_raises_before_ffmpeg(monkeypatch):
    calls = []
    monkeypatch.setattr(speed_mod.subprocess, "run",
                        lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match=re.escape(SPEED_RANGE_ERROR)):
        apply_speed(make_sine(300), 3.0)
    assert calls == []


# ---------- wiring contracts (source-level; importing server/tts needs torch) ----------

def test_warning_removed_from_server():
    src = (REPO_ROOT / "silero_api_server" / "server.py").read_text(encoding="utf-8")
    assert "Speed adjustment not supported" not in src
    assert "validate_speed(request.speed)" in src
    assert 'HTTPException(status_code=400, detail=SPEED_RANGE_ERROR)' in src
    assert "tts_service.generate(voice, text, speed=speed)" in src

def test_server_names_are_imported():
    """AST contract (review blocker #1): substring checks pass even without
    the import; verify validate_speed/SPEED_RANGE_ERROR are really imported
    from silero_api_server.speed and referenced."""
    import ast
    src = (REPO_ROOT / "silero_api_server" / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "silero_api_server.speed":
            imported.update(alias.name for alias in node.names)
    assert {"validate_speed", "SPEED_RANGE_ERROR"} <= imported, (
        f"missing imports, got: {imported or 'none'}")
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "validate_speed" in used and "SPEED_RANGE_ERROR" in used

def test_speed_applied_before_silence_prepend():
    src = (REPO_ROOT / "silero_api_server" / "tts.py").read_text(encoding="utf-8")
    apply_idx = src.index("audio = apply_speed(audio, speed)")
    silence_idx = src.index("AudioSegment.silent(200")
    assert apply_idx < silence_idx, "atempo must run before the 200ms silence prepend"

def test_tts_generate_accepts_speed_with_default():
    src = (REPO_ROOT / "silero_api_server" / "tts.py").read_text(encoding="utf-8")
    m = re.search(r"def generate\(self, speaker, text, session=\"\",(?: ssml=False,)? speed=1\.0\)", src)
    assert m, "generate() must take speed with identity default (unchanged default behavior)"
