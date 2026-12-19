"""Stress-mark handling for Russian synthesis (issue #4).

Two mechanisms:

1. Manual syntax — Silero's native ``+`` before a stressed vowel
   (``зам+ок``). Such text passes through the pipeline untouched; words
   containing ``+`` are never modified by auto-stressing.

2. Auto stress placement via the optional ``ruaccent`` library.
   Controlled by the ``STRESS_LIB`` environment variable:
   ``ruaccent`` (default) or ``off`` (instant rollback without rebuild).
   The import is lazy; when the library is missing the server keeps
   working without auto-stress and logs a single warning.
"""

import os
import re
import threading

from loguru import logger

STRESS_LIB_ENV = "STRESS_LIB"
STRESS_LIB_RUACCENT = "ruaccent"
STRESS_LIB_OFF = "off"

_loaded = False
_lock = threading.Lock()
_accentizer = None  # callable(text: str) -> str, or None when unavailable
_PLACEHOLDER_FMT = "zzkeep{0}zz"


def get_stress_mode() -> str:
    """Resolve STRESS_LIB env var; unknown/empty values fall back to off."""
    raw = (os.environ.get(STRESS_LIB_ENV) or "").strip().lower()
    if raw == "":
        return STRESS_LIB_RUACCENT  # Nick's decision 2026-12-18: on by default
    if raw in (STRESS_LIB_RUACCENT, STRESS_LIB_OFF):
        return raw
    logger.warning(f"Unknown STRESS_LIB='{raw}', auto-stress disabled")
    return STRESS_LIB_OFF


def _load_accentizer():
    """Lazy import of ruaccent; returns a text->text callable or None.

    Thread-safe: FastAPI sync endpoints run in a threadpool, so the first
    concurrent requests must not double-load models or let late threads
    observe ``_loaded`` before the accentizer exists (double-checked
    locking; the heavy load happens once while others wait).
    """
    global _loaded, _accentizer
    if _loaded:
        return _accentizer
    with _lock:
        if _loaded:
            return _accentizer
        _accentizer = _try_init_accentizer()
        _loaded = True
    return _accentizer


def _try_init_accentizer():
    global _accentizer
    try:
        from ruaccent import add_accents  # type: ignore

        if callable(add_accents):
            _accentizer = add_accents
            logger.info("ruaccent auto-stress enabled")
            return _accentizer
    except Exception:
        pass
    try:
        from ruaccent import RUAccent  # type: ignore

        accentizer = RUAccent()
        # Downloads ONNX models on first use (cached afterwards); '+' output
        # matches Silero's native stress syntax and is restored by process_all.
        accentizer.load(omograph_model_size="turbo2", use_dictionary=False,
                        tiny_mode=False)
        _accentizer = accentizer.process_all
        logger.info("ruaccent auto-stress enabled (accentuator turbo2)")
    except Exception as exc:
        _accentizer = None
        logger.warning(
            f"STRESS_LIB=ruaccent requested but the library is unavailable "
            f"({exc.__class__.__name__}: {exc}); continuing without auto-stress"
        )
    return _accentizer


def reset_loader_state():
    """Forget the cached accentizer (tests / runtime model reloads)."""
    global _loaded, _accentizer
    with _lock:
        _loaded = False
        _accentizer = None


def _mask_manual_words(text: str) -> tuple[str, dict[str, str]]:
    """Replace words that already carry '+' with neutral placeholders so
    the auto-stresser cannot touch them, but still sees them as context."""
    replacements: dict[str, str] = {}
    manual_re = re.compile(r"\S*\+\S*")

    def _sub(match: re.Match) -> str:
        token = match.group(0)
        key = _PLACEHOLDER_FMT.format(len(replacements))
        replacements[key] = token
        return key

    return manual_re.sub(_sub, text), replacements


def _unmask(text: str, replacements: dict[str, str]) -> str:
    for key, token in replacements.items():
        text = text.replace(key, token)
    return text


def apply_auto_stress(text: str, mode: str | None = None) -> str:
    """Add automatic stress marks to Russian text.

    * ``mode`` — explicit STRESS_LIB value; when None it is read from env.
    * Words with a manual ``+`` marker are preserved verbatim.
    * Any failure inside the stress library returns the text unchanged.
    """
    if not text:
        return text
    if mode is None:
        mode = get_stress_mode()
    if mode != STRESS_LIB_RUACCENT:
        return text
    accentizer = _load_accentizer()
    if accentizer is None:
        return text
    masked, saved = _mask_manual_words(text)
    try:
        stressed = accentizer(masked)
    except Exception as exc:  # never break TTS because of the stress lib
        logger.warning(f"ruaccent failed on input, using text as-is: {exc}")
        return text
    return _unmask(stressed, saved)
