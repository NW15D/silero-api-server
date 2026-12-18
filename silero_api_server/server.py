
import pathlib
import os
import re
from fastapi import FastAPI, Response, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
from silero_api_server.tts import SileroTtsService
from loguru import logger
from typing import Optional

module_path = pathlib.Path(__file__).resolve().parent
os.chdir(module_path)
SAMPLE_PATH = pathlib.Path("samples")

tts_service = SileroTtsService(f"{module_path}//{SAMPLE_PATH}")
app = FastAPI()

# Make sure the samples directory exists
if not SAMPLE_PATH.exists():
    SAMPLE_PATH.mkdir()

if len(list(SAMPLE_PATH.iterdir())) == 0:
    logger.info("Samples empty, generating new samples.")
    tts_service.generate_samples()

app.mount(f"/samples",StaticFiles(directory=module_path.joinpath(SAMPLE_PATH)),name='samples')
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Voice(BaseModel):
    speaker: str
    text: str
    session: Optional[str] = None

class SampleText(BaseModel):
    text: Optional[str]

class SessionPayload(BaseModel):
    path: Optional[str]

class ModelSelection(BaseModel):
    id: str

class OpenAI_Speech_Request(BaseModel):
    model: Optional[str] = "tts-1"
    input: str
    voice: Optional[str] = "baya"
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0
    instructions: Optional[str] = None
    api_key: Optional[str] = None

@app.get("/tts/speakers")
def speakers(request: Request):
    voices = [
        {
            "name":speaker,
            "voice_id":speaker,
            "preview_url": f"{str(request.base_url)}{SAMPLE_PATH}/{speaker}.wav"
        } for speaker in tts_service.get_speakers()
    ]
    return voices

@app.post("/tts/generate")
def generate(voice: Voice):
    # Clean elipses
    voice.text = voice.text.replace("*","")
    try:
        if voice.session:
            audio = tts_service.generate(voice.speaker, voice.text, voice.session)
        else:
            audio = tts_service.generate(voice.speaker, voice.text)
        return FileResponse(audio)
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=f"{voice.speaker} generation failed: {e}")
    
@app.get("/tts/sample")
def play_sample(speaker: str):
    return FileResponse(f"{SAMPLE_PATH}/{speaker}.wav",status_code=200)

@app.post("/tts/generate-samples")
def generate_samples(sample_text: Optional[str] = ""):
    tts_service.update_sample_text(sample_text)
    tts_service.generate_samples()
    return Response("Generated samples",status_code=200)

@app.post("/tts/session")
def init_session(sessionPayload: SessionPayload):
    tts_service.init_sessions_path(sessionPayload.path)
    return Response(f"Session path created at {sessionPayload.path}")

@app.get("/tts/model")
def get_models():
    return JSONResponse(list(tts_service.langs.keys()),status_code=200)

@app.post("/tts/model")
def set_model(model: ModelSelection):
    try:
        tts_service.load_model(model.id)
        return Response(status_code=200)
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")

# SSML support (issue #1)
SSML_TAGS = {"speak", "p", "s", "break", "prosody"}
SSML_AUTOWRAP_TAGS = {"break", "prosody"}
SSML_TAG_RE = re.compile(r"<\s*(/?)\s*([a-zA-Z][a-zA-Z0-9]*)([^<>]*?)(/?)\s*>")
SSML_MAX_BREAK_MS = 5000
MAX_INPUT_CHARS = 4096


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


def prepare_text(raw: str):
    """Decide whether raw input is SSML and return (mode, prepared_text).

    SSML mode is selected when the text (after lstrip) starts with <speak,
    or when it uses pause/intonation markup (<break>/<prosody>) without a
    root element - then it is auto-wrapped into <speak>...</speak>.
    Anything else is plain text with tags stripped (legacy behavior).
    """
    if raw.lstrip().startswith("<speak"):
        return "ssml", raw.strip()

    tags = {m.group(2).lower() for m in SSML_TAG_RE.finditer(raw)}
    if tags & SSML_AUTOWRAP_TAGS:
        return "ssml", f"<speak>{raw.strip()}</speak>"

    return "plain", _strip_tags(raw)


def validate_ssml(ssml: str) -> None:
    """Validate SSML markup: tag whitelist and total break duration."""
    for match in SSML_TAG_RE.finditer(ssml):
        tag = match.group(2).lower()
        if tag not in SSML_TAGS:
            raise HTTPException(
                status_code=400,
                detail=f"SSML tag <{tag}> is not supported. Allowed: {', '.join(sorted(SSML_TAGS))}",
            )

    total_ms = 0
    for match in re.finditer(r"<\s*break\b([^<>]*?)/?\s*>", ssml, re.I):
        attrs = match.group(1)
        time_match = re.search(r"time\s*=\s*[\"']([^\"']+)[\"']", attrs, re.I)
        if not time_match:
            continue
        raw = time_match.group(1).strip().lower()
        unit_match = re.match(r"^(\d+(?:\.\d+)?)\s*(ms|s)?$", raw)
        if not unit_match:
            raise HTTPException(status_code=400, detail=f"Invalid break time: '{raw}'")
        value = float(unit_match.group(1))
        unit = unit_match.group(2)
        if unit == "ms":
            total_ms += value
        elif unit == "s":
            total_ms += value * 1000
        else:
            raise HTTPException(status_code=400, detail=f"Invalid break time: '{raw}' (use s or ms)")

    if total_ms > SSML_MAX_BREAK_MS:
        raise HTTPException(
            status_code=400,
            detail=f"Total break time {int(total_ms)}ms exceeds {SSML_MAX_BREAK_MS}ms",
        )


# Supported voices for OpenAI API
SUPPORTED_VOICES = {"aidar", "baya", "kseniya", "xenia"}

# MIME type mapping for audio formats
AUDIO_MIME_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",  # Will be converted to wav with warning
    "ogg": "audio/ogg"   # OGG Opus for Telegram voice messages
}

@app.post("/v1/audio/speech")
def openai_speech(request: OpenAI_Speech_Request):
    # Validate voice
    voice = request.voice or "baya"
    if voice not in SUPPORTED_VOICES:
        raise HTTPException(
            status_code=400, 
            detail=f"Voice '{voice}' not supported. Use one of: {', '.join(SUPPORTED_VOICES)}"
        )
    
    # Log ignored parameters for OpenAI compatibility
    if request.model and request.model not in ["tts-1", "tts-1-hd"]:
        logger.warning(f"Model '{request.model}' not supported by Silero, using default")
    
    if request.speed and request.speed != 1.0:
        logger.warning(f"Speed adjustment not supported by Silero, ignoring speed={request.speed}")
    
    if request.instructions:
        logger.warning(f"Instructions not supported by Silero, ignoring: {request.instructions}")
    
    if request.api_key:
        logger.warning(f"API key not required for local Silero server, ignoring")
    
    # Clean ellipses
    raw_text = request.input.replace("*", "")

    mode, text = prepare_text(raw_text)
    is_ssml = mode == "ssml"

    if is_ssml:
        validate_ssml(text)
        bare_text = _strip_tags(text)
    else:
        bare_text = text

    # Validate input length (prevent DoS) - OpenAI limit is 4096, counted on
    # bare text without SSML tags
    if len(bare_text) > MAX_INPUT_CHARS:
        raise HTTPException(status_code=400, detail="Input text too long (max 4096 characters)")

    try:
        if is_ssml:
            try:
                audio_path = tts_service.generate(voice, text, ssml=True)
            except ValueError as e:
                if "use <s> sentences" in str(e):
                    raise HTTPException(status_code=400, detail=str(e))
                raise
        else:
            audio_path = tts_service.generate(voice, text)
        
        # Determine output format
        response_format = request.response_format or "mp3"
        
        # Handle pcm format - convert to wav with warning
        if response_format == "pcm":
            logger.warning("PCM format not supported by Silero, returning WAV instead")
            response_format = "wav"
        elif response_format not in AUDIO_MIME_TYPES:
            logger.warning(f"Unknown format '{response_format}', using mp3")
            response_format = "mp3"
        
        # Convert to requested format if not wav
        if response_format != "wav":
            from pydub import AudioSegment
            audio = AudioSegment.from_wav(audio_path)
            
            # Export to requested format
            output_path = audio_path.with_suffix(f".{response_format}")
            if response_format == "mp3":
                audio.export(output_path, format="mp3")
            elif response_format == "opus":
                audio.export(output_path, format="opus")
            elif response_format == "aac":
                audio.export(output_path, format="aac")
            elif response_format == "flac":
                audio.export(output_path, format="flac")
            elif response_format == "ogg":
                # OGG Opus for Telegram - requires specific parameters
                # Mono, 24kHz, OPUS codec
                audio = audio.set_channels(1).set_frame_rate(24000)
                audio.export(output_path, format="ogg", codec="libopus", bitrate="128k")
            
            # Clean up original wav
            import os
            os.remove(audio_path)
            audio_path = output_path
        
        # Return with proper Content-Type and cleanup
        mime_type = AUDIO_MIME_TYPES.get(response_format, "audio/wav")
        
        # Use generator to stream response and cleanup after
        def file_generator():
            try:
                with open(audio_path, 'rb') as f:
                    while chunk := f.read(8192):
                        yield chunk
            finally:
                # Cleanup temp files after streaming
                import shutil
                temp_dir = audio_path.parent
                try:
                    shutil.rmtree(temp_dir)
                except Exception as cleanup_error:
                    logger.warning(f"Failed to cleanup temp dir {temp_dir}: {cleanup_error}")
        
        return StreamingResponse(
            file_generator(),
            media_type=mime_type,
            headers={"Content-Disposition": f"attachment; filename=speech.{response_format}"}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8001)
