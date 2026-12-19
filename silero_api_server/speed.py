"""Speed (tempo) adjustment for generated audio via ffmpeg `atempo`.

Kept intentionally dependency-light (pydub + ffmpeg, no torch) so it is
unit-testable without loading the TTS model. See issue #2.
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from pydub import AudioSegment

SPEED_MIN = 0.5
SPEED_MAX = 2.0
SPEED_RANGE_ERROR = "speed must be between 0.5 and 2.0"


def validate_speed(speed: Optional[float]) -> float:
    """Return a usable speed factor. None means 1.0 (no change).

    Raises ValueError(SPEED_RANGE_ERROR) for anything outside
    [SPEED_MIN, SPEED_MAX] (including NaN/non-numeric values).
    """
    if speed is None:
        return 1.0
    try:
        value = float(speed)
    except (TypeError, ValueError):
        raise ValueError(SPEED_RANGE_ERROR) from None
    # NaN-safe: comparisons with NaN are False -> rejected below.
    if not (SPEED_MIN <= value <= SPEED_MAX):
        raise ValueError(SPEED_RANGE_ERROR)
    return value


def apply_speed(audio: AudioSegment, speed: Optional[float]) -> AudioSegment:
    """Change tempo of `audio` by `speed` using ffmpeg `atempo` (pitch kept).

    ffmpeg atempo is exact for the requested factor and supports the whole
    [0.5, 2.0] range natively, unlike pydub.effects.speedup which is a
    lossy chunk-truncation hack and cannot slow audio down.
    speed == 1.0 / None returns the segment unchanged (ffmpeg not invoked).
    """
    factor = validate_speed(speed)
    if factor == 1.0:
        return audio
    with tempfile.TemporaryDirectory(prefix="silero-speed-") as tmp:
        src = Path(tmp) / "in.wav"
        dst = Path(tmp) / "out.wav"
        audio.export(src, format="wav")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(src),
            "-filter:a", f"atempo={factor:.6g}",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg atempo failed: {proc.stderr.strip()}")
        result = AudioSegment.from_wav(dst)
    return result
