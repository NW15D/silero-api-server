# OpenAI API Compatibility Report

## 1. Silero TTS Implementation Analysis

### Current Implementation
Based on [examples_tts_cis.ipynb](https://github.com/snakers4/silero-models/blob/master/examples_tts_cis.ipynb):

**Silero capabilities:**
- Only generates **WAV** format (48kHz sample rate)
- Supports multiple speakers per model
- Uses `model.apply_tts()` or `model.save_wav()` methods
- No native support for speed adjustment
- No native support for output format conversion

**Available models:**
- `v5_cis_base` - requires stress marks for all languages
- `v5_cis_base_nostress` - stress marks only for slavic languages
- `v5_cis_ext` - extended model

**Speakers (examples):**
- Russian: `aidar`, `baya`, `kseniya`, `xenia`, `eugene`, `random`
- Ukrainian: `ukr_igor`, `ukr_maria`, etc.

### Implementation Status: ✅ CORRECT
The current implementation properly uses Silero's `save_wav()` method.

---

## 2. Audio Format Conversion (WAV → MP3/Opus)

### Current Implementation
Using `pydub.AudioSegment` for conversion:

```python
from pydub import AudioSegment
audio = AudioSegment.from_wav(audio_path)
audio.export(output_path, format="mp3")  # or "opus", "aac", "flac"
```

### Status: ✅ CORRECT
- pydub uses ffmpeg under the hood
- Supports all required formats: mp3, opus, aac, flac, wav
- FFmpeg is available at `/usr/bin/ffmpeg`

### Supported Formats Mapping
| OpenAI Format | pydub format | MIME Type |
|---------------|--------------|-----------|
| mp3 | mp3 | audio/mpeg |
| opus | opus | audio/opus |
| aac | aac | audio/aac |
| flac | flac | audio/flac |
| wav | wav | audio/wav |
| pcm | ❌ NOT SUPPORTED | - |

**Note:** `pcm` format is NOT supported (raw PCM without WAV header). OpenAI returns 24kHz 16-bit PCM, but Silero outputs 48kHz WAV.

---

## 3. OpenAI API Parameters Compatibility

### Full Parameter List from OpenAI API

| Parameter | OpenAI Type | Current Implementation | Status | Notes |
|-----------|-------------|------------------------|--------|-------|
| `model` | string (enum) | Accepted, ignored | ⚠️ STUB | tts-1, tts-1-hd, gpt-4o-mini-tts |
| `input` | string (max 4096) | ✅ Used | ✅ OK | Limited to 5000 chars in our impl |
| `voice` | string (enum) | ✅ Validated | ✅ OK | aidar, baya, kseniya, xenia |
| `response_format` | string (enum) | ✅ Implemented | ✅ OK | mp3, opus, aac, flac, wav |
| `speed` | float (0.25-4.0) | Accepted, ignored | ⚠️ STUB | Silero doesn't support speed |
| `instructions` | string | ❌ NOT IMPLEMENTED | ❌ MISSING | Only for gpt-4o-* models |

### Missing Parameters

#### `instructions` (string)
- **OpenAI Description:** Instructions to control accent, emotion, tone, etc.
- **Supported models:** gpt-4o-mini-tts, gpt-4o-tts
- **Current status:** NOT IMPLEMENTED
- **Silero support:** ❌ No equivalent feature
- **Recommendation:** Add as stub (accept but ignore with warning)

---

## 4. Required Fixes

### Fix 1: Add `instructions` parameter stub
```python
class OpenAI_Speech_Request(BaseModel):
    model: Optional[str] = "tts-1"
    input: str
    voice: Optional[str] = "baya"
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0
    instructions: Optional[str] = None  # ADD THIS
```

And in handler:
```python
if request.instructions:
    logger.warning(f"instructions parameter not supported by Silero, ignoring: {request.instructions}")
```

### Fix 2: Add `pcm` format stub
Currently returns error. Should either:
- Option A: Return WAV instead with warning
- Option B: Convert WAV to raw PCM (strip header)

Recommendation: Option A (return WAV with warning log)

### Fix 3: Add warning for ignored parameters
```python
if request.speed != 1.0:
    logger.warning(f"speed parameter not supported by Silero, using default (1.0)")
```

---

## 5. Summary

| Feature | Status |
|---------|--------|
| Basic TTS | ✅ Working |
| Voice validation | ✅ Working |
| Format conversion (mp3, opus, aac, flac) | ✅ Working |
| Error handling | ✅ Fixed |
| `model` stub | ⚠️ Silent ignore |
| `speed` stub | ⚠️ Silent ignore |
| `instructions` stub | ❌ Missing |
| `pcm` format | ❌ Not supported |

### Recommended Actions
1. Add `instructions` parameter to request model
2. Add logging warnings for ignored parameters
3. Handle `pcm` format (return WAV with warning)
4. Update README with OpenAI compatibility notes
