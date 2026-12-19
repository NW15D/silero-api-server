# Changelog

## 2.0.0 (2026-12-19)

Version bump for the December merge wave (MR !1-!8): auto-stress, SSML passthrough, speed control, OpenAI-compatible endpoint, security hardening, refactor, CHANGELOG and README refresh. See entries below and the 2026-12-19 section for details.

## 2026-12-19 — merge wave (MR !1–!6, main HEAD 6f96646)

### Added
- **Auto-stress (issue #4)**: automatic stress placement for Russian plain text via the optional `ruaccent` library (`silero_api_server/stress.py`, accentuator turbo2). On by default (`STRESS_LIB` unset → `ruaccent`); `STRESS_LIB=off` disables without rebuild. Manual `+` markers pass through untouched; SSML input is never modified. Install extra: `pip install .[stress]` (`stress = ["ruaccent>=1.6"]`).
- **SSML passthrough (issue #1)**: `<speak>` input is parsed and honored (`<break/>` etc.) instead of being escaped; plain text with HTML tags is stripped, not 500s. Auto-stress is scoped to the plain-text path only.
- **Speed control (issue #2, !1)**: `speed` parameter on `/v1/audio/speech` via ffmpeg `atempo`, applied to speech before the 200 ms silence prepend; `speed=1.0`/`None` is a no-op.
- **OpenAI-compatible endpoint (issue #3, !2)**: `POST /v1/audio/speech` with `input`/`voice`/`response_format` (`wav`, `pcm`, `mp3`), dynamic voice resolution against the loaded model.
- **Security hardening (issue #10, !5)**: request validation on the HTTP API.
- Test suite reorganized into `tests/api/` (SSML, security, speed) and `tests/unit/` (TTS internals, concurrency, sample rate); 171 passed / 2 skipped on merged main.

### Changed
- **Refactor (!6, issue #5)**: locked generate wrapper carrying ssml/speed through one code path; duplicate tempo/silence blocks removed from `_generate_plain`.

### Deploy
- oc (`/ai/silero-api-server`) fast-forwarded to 6f96646, `xtts.service` restarted (uvicorn :8001); `ruaccent==1.6.0` installed into the `silero` conda env, live-tested: auto-stress active (`З+амок р+ядом с рек+ой`), manual `+` passthrough, SSML breaks, speed, PCM output all verified 200.
