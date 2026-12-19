"""Unit tests for issue #3: OpenAI-compat — real PCM, voices eugene/random,
model/instructions/api_key warning noise.

Run from repo root:  python -m pytest -q
No torch/fastapi model load required — openai_compat.py is import-light by
design (same pattern as issue #2), and server.py wiring is checked at the
source level (importing it would load torch and the real model).
"""

import array
import ast
import math
import random
import re
import sys
from pathlib import Path

import pytest
from pydub import AudioSegment

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from silero_api_server import openai_compat  # noqa: E402
from silero_api_server.openai_compat import (  # noqa: E402
    PCM_CONTENT_TYPE,
    PCM_SAMPLE_RATE,
    UnknownVoiceError,
    model_notice_level,
    render_pcm,
    resolve_voice,
)

SERVER_SRC = (REPO_ROOT / "silero_api_server" / "server.py").read_text(
    encoding="utf-8"
)

# Speakers of the real v5_ru model (eugene exists in the model but was
# missing from the old static SUPPORTED_VOICES set).
MODEL_SPEAKERS = ["aidar", "baya", "eugene", "kseniya", "xenia"]


def make_sine_wav(path: Path, duration_ms: int = 500, frame_rate: int = 48000,
                  frequency: float = 220.0, amplitude: int = 12000) -> None:
    """Mono 16-bit sine wav at the service-native rate (deterministic)."""
    n = int(frame_rate * duration_ms // 1000)
    a = array.array(
        "h",
        (int(amplitude * math.sin(2 * math.pi * frequency * i / frame_rate))
         for i in range(n)),
    )
    seg = AudioSegment(a.tobytes(), sample_width=2, frame_rate=frame_rate,
                       channels=1)
    seg.export(str(path), format="wav")


# ---------- A3.1: response_format=pcm -> real raw PCM ----------

def test_pcm_constants_follow_openai_spec():
    assert PCM_SAMPLE_RATE == 24000
    assert PCM_CONTENT_TYPE == "audio/pcm"


def test_render_pcm_is_headerless_24k_s16le_mono(tmp_path):
    src = tmp_path / "output.wav"
    make_sine_wav(src, duration_ms=500, frame_rate=48000)
    pcm = render_pcm(src)
    assert not pcm.startswith(b"RIFF")          # no WAV header
    assert not pcm.startswith(b"OggS")
    assert len(pcm) % 2 == 0                    # s16le frames
    decoded = AudioSegment(pcm, sample_width=2,
                           frame_rate=PCM_SAMPLE_RATE, channels=1)
    # duration must match the source wav within 20 ms (A3.1)
    assert abs(len(decoded) - 500) <= 20


def test_render_pcm_from_native_rate_matches(tmp_path):
    # service.sample_rate may be 8000/24000/48000; resample must be correct
    for rate in (8000, 24000, 48000):
        src = tmp_path / f"out_{rate}.wav"
        make_sine_wav(src, duration_ms=400, frame_rate=rate)
        decoded = AudioSegment(render_pcm(src), sample_width=2,
                               frame_rate=PCM_SAMPLE_RATE, channels=1)
        assert abs(len(decoded) - 400) <= 20


def test_server_pcm_branch_returns_raw_pcm():
    # the old fake-PCM (WAV substitution with warning) must be gone
    assert "returning WAV instead" not in SERVER_SRC
    assert "response_format = \"wav\"" not in re.search(
        r"if response_format == \"pcm\":[\s\S]*?elif response_format not in",
        SERVER_SRC).group(0)
    assert "render_pcm(" in SERVER_SRC
    assert '"X-Sample-Rate"' in SERVER_SRC
    assert "PCM_CONTENT_TYPE" in SERVER_SRC


# ---------- A3.2: voices eugene / random / unknown ----------

def test_resolve_voice_eugene_dynamic_set():
    assert resolve_voice("eugene", MODEL_SPEAKERS) == "eugene"


def test_resolve_voice_random_selects_model_speaker():
    random.seed(1234)
    first = resolve_voice("random", MODEL_SPEAKERS)
    assert first in MODEL_SPEAKERS
    # random resolution happens BEFORE the validity check and is stable
    random.seed(1234)
    assert resolve_voice("random", MODEL_SPEAKERS) == first


def test_resolve_voice_default_unchanged():
    assert resolve_voice(None, MODEL_SPEAKERS) == "baya"
    assert resolve_voice("", MODEL_SPEAKERS) == "baya"


def test_resolve_voice_unknown_raises_with_listing():
    with pytest.raises(UnknownVoiceError) as exc:
        resolve_voice("snoop", MODEL_SPEAKERS)
    msg = str(exc.value)
    assert "snoop" in msg
    for speaker in MODEL_SPEAKERS:
        assert speaker in msg
    assert "random" in msg


def test_resolve_voice_empty_speakers_is_explicit_error():
    # model not loaded / switched mid-flight -> 400, not a 500 via fallback
    with pytest.raises(UnknownVoiceError):
        resolve_voice("baya", [])
    with pytest.raises(UnknownVoiceError):
        resolve_voice("random", [])


def test_server_uses_dynamic_speakers():
    # no static whitelist left in the handler path
    assert "SUPPORTED_VOICES" not in SERVER_SRC
    assert "resolve_voice(request.voice, tts_service.get_speakers())" in SERVER_SRC
    assert "UnknownVoiceError" in SERVER_SRC
    # HTTP 400 on unknown voice
    assert re.search(
        r"except UnknownVoiceError.*HTTPException\(\s*status_code=400",
        SERVER_SRC, re.S)
    # random pick is logged (A3.2: voice=random -> one of model.speakers in log)
    assert re.search(r'if request\.voice == "random":\s*logger\.debug\(',
                     SERVER_SRC)


# ---------- A3.3: model-warning levels ----------

@pytest.mark.parametrize("model", ["silero-v5-ru", "silero", "silero-v4",
                                   "tts-1", "tts-1-hd"])
def test_known_model_names_are_debug(model):
    assert model_notice_level(model) == "debug"


def test_unknown_model_still_warns():
    assert model_notice_level("gpt-4o") == "warning"
    # spec says silero-*: bare "silerofoo" is not a silero alias
    assert model_notice_level("silerofoo") == "warning"


def test_absent_model_is_silent():
    assert model_notice_level(None) is None
    assert model_notice_level("") is None


def test_server_model_logging():
    assert re.search(r'model_level = model_notice_level\(request\.model\)',
                     SERVER_SRC)
    warn = re.search(r"if model_level == \"warning\":\s*"
                     r"logger\.warning\(f\"Model ", SERVER_SRC)
    dbg = re.search(r"elif model_level == \"debug\":\s*"
                    r"logger\.debug\(f\"Model ", SERVER_SRC)
    assert warn and dbg
    # only one WARNING call for model at all
    assert len(re.findall(r"logger\.warning\(f\"Model ", SERVER_SRC)) == 1


# ---------- A3.4: instructions / api_key noise -> debug ----------

def test_instructions_api_key_no_longer_warn():
    assert 'logger.warning(f"Instructions' not in SERVER_SRC
    assert 'logger.debug(f"Instructions' in SERVER_SRC
    assert re.search(r"if request\.api_key:\s*"
                     r"logger\.debug\(", SERVER_SRC)
    assert "logger.warning(\"API key" not in SERVER_SRC
    assert "logger.warning(f\"API key" not in SERVER_SRC


# ---------- A3.5: format mapping regression ----------

def _audio_mime_types() -> dict:
    tree = ast.parse(SERVER_SRC)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "AUDIO_MIME_TYPES":
                    return ast.literal_eval(node.value)
    raise AssertionError("AUDIO_MIME_TYPES not found in server.py")


@pytest.mark.parametrize("fmt,mime", [
    ("mp3", "audio/mpeg"),
    ("opus", "audio/opus"),
    ("aac", "audio/aac"),
    ("flac", "audio/flac"),
    ("wav", "audio/wav"),
    ("ogg", "audio/ogg"),
    ("pcm", "audio/pcm"),
])
def test_mime_mapping(fmt, mime):
    assert _audio_mime_types()[fmt] == mime


def test_unknown_format_fallback_kept():
    # non-pcm unknown formats still fall back to mp3
    assert re.search(r"elif response_format not in AUDIO_MIME_TYPES:\s*"
                     r"logger\.warning\([^)]*\)\s*"
                     r"response_format = \"mp3\"", SERVER_SRC)


def test_speed_warning_untouched_here():
    # issue #2 owns the speed block; #3 must not change it
    assert "Speed adjustment not supported" in SERVER_SRC or \
        "validate_speed" in SERVER_SRC
