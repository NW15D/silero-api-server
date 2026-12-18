"""OpenAI-compat helpers for POST /v1/audio/speech (issue #3).

Kept import-light (no torch, no FastAPI) so unit tests can run without
a loaded model — same pattern as speed.py from issue #2.
"""

import random
from pathlib import Path
from typing import Optional, Sequence, Union

# OpenAI speech spec: response_format="pcm" is raw PCM —
# 24 kHz, signed 16-bit little-endian, mono, no container/header.
# We resample from the service's native sample_rate (do NOT strip the
# header off the native-rate file).
PCM_SAMPLE_RATE = 24000
PCM_CONTENT_TYPE = "audio/pcm"

DEFAULT_VOICE = "baya"
RANDOM_VOICE = "random"

# Voice validation runs against the dynamic speakers set of the loaded
# model (it can be switched at runtime via POST /tts/model); an empty set
# is an explicit 400, not a silent fallback.


class UnknownVoiceError(ValueError):
    """Requested voice is not available in the loaded model."""


def resolve_voice(voice: Optional[str], speakers: Sequence[str]) -> str:
    """Resolve a requested voice against the loaded model's speakers.

    - None/empty  -> DEFAULT_VOICE (unchanged default behaviour)
    - "random"    -> random.choice over the speakers (picked BEFORE the
                     validity check; sorted for reproducible seeding)
    - known voice -> returned as-is (validated against the dynamic set,
                     so voices that exist in the model — e.g. "eugene" —
                     work without code changes)
    - otherwise   -> UnknownVoiceError listing available voices
    """
    if not speakers:
        # Model not loaded/switched mid-flight: explicit 400, not a 500
        # from generate() rejecting a fallback voice missing in the model.
        raise UnknownVoiceError(
            "No voices available in the loaded model"
        )
    available = sorted(speakers)
    requested = voice or DEFAULT_VOICE
    if requested == RANDOM_VOICE:
        return random.choice(available)
    if requested in available:
        return requested
    raise UnknownVoiceError(
        f"Voice '{requested}' not supported. "
        f"Use one of: {', '.join(available)} or 'random'"
    )


def model_notice_level(model: Optional[str]) -> Optional[str]:
    """Log level for the (ignored) OpenAI `model` field.

    The field never affects generation — the loaded Silero model is
    always used. OpenAI names (tts-1*) and explicit silero-* aliases are
    expected from compat clients and log at debug; genuinely unknown
    names keep a warning signal.
    """
    if not model:
        return None
    if model == "silero" or model.startswith("silero-") or model.startswith("tts-1"):
        return "debug"
    return "warning"


def render_pcm(wav_path: Union[str, Path]) -> bytes:
    """Convert a generated WAV to true OpenAI raw PCM.

    s16le / mono / 24000 Hz, headerless — resampled from the source
    (service-native) rate, per the OpenAI /v1/audio/speech spec.
    """
    from pydub import AudioSegment  # lazy: keeps module import-light

    segment = AudioSegment.from_wav(str(wav_path))
    segment = (
        segment.set_channels(1)
        .set_frame_rate(PCM_SAMPLE_RATE)
        .set_sample_width(2)
    )
    return segment.raw_data
