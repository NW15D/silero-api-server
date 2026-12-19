
import pathlib
import hmac
import os
from fastapi import FastAPI, Response, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn
from silero_api_server.tts import SileroTtsService
from silero_api_server.openai_compat import (
    PCM_CONTENT_TYPE,
    PCM_SAMPLE_RATE,
    UnknownVoiceError,
    model_notice_level,
    render_pcm,
    resolve_voice,
)
from silero_api_server.speed import validate_speed, SPEED_RANGE_ERROR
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

# Security (issue #10): wildcard origins must not carry credentials.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_api_key(request: Request) -> None:
    """Optional bearer auth (issue #10 / A6.1).

    If SILERO_API_KEY env is set, mutating endpoints require
    'Authorization: Bearer <key>'. If the env is unset, behavior is unchanged
    (backward compatibility for existing clients, e.g. kite-dub/HA).
    """
    api_key = os.environ.get("SILERO_API_KEY")
    if not api_key:
        return
    auth = request.headers.get("Authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        token.encode("utf-8"), api_key.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


def _sessions_root() -> pathlib.Path:
    """Containment root for /tts/session paths (issue #10 / A6.2)."""
    return pathlib.Path(tts_service.sessions_path or "sessions").resolve()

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
def generate(voice: Voice, request: Request):
    # Clean elipses
    voice.text = voice.text.replace("*","")
    # Prevent DoS via overly long input (issue #10 / A6.3)
    if len(voice.text) > 4096:
        raise HTTPException(status_code=400, detail="Input text too long (max 4096 characters)")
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
def generate_samples(sample_text: Optional[str] = "", request: Request = None):
    _require_api_key(request)
    tts_service.update_sample_text(sample_text)
    tts_service.generate_samples()
    return Response("Generated samples",status_code=200)

@app.post("/tts/session")
def init_session(sessionPayload: SessionPayload, request: Request):
    _require_api_key(request)
    path = sessionPayload.path
    if path:
        # Resolve and confine to the sessions root (issue #10 / A6.2):
        # traversal ("../") and absolute paths outside the root are rejected.
        root = _sessions_root()
        target = (root / path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            logger.warning(f"Rejected out-of-root session path: {path!r}")
            raise HTTPException(status_code=400, detail="Session path outside sessions root")
        path = str(target)
    tts_service.init_sessions_path(path)
    return Response(f"Session path created at {path}")

@app.get("/tts/model")
def get_models():
    return JSONResponse(list(tts_service.langs.keys()),status_code=200)

@app.post("/tts/model")
def set_model(model: ModelSelection, request: Request):
    _require_api_key(request)
    try:
        tts_service.load_model(model.id)
        return Response(status_code=200)
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=400, detail=f"Failed to load model: {e}")

# Voice validation is dynamic against the loaded model's speakers
# (issue #3) — see openai_compat.resolve_voice; no static whitelist here.

# MIME type mapping for audio formats
AUDIO_MIME_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",  # Raw PCM per OpenAI spec (24kHz s16le mono, issue #3)
    "ogg": "audio/ogg"   # OGG Opus for Telegram voice messages
}

@app.post("/v1/audio/speech")
def openai_speech(request: OpenAI_Speech_Request):
    # Validate voice against the dynamic speakers of the loaded model;
    # "random" is resolved to a random speaker BEFORE the check (issue #3)
    try:
        voice = resolve_voice(request.voice, tts_service.get_speakers())
    except UnknownVoiceError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if request.voice == "random":
        logger.debug(f"voice=random resolved to '{voice}'")
    
    # Log ignored parameters for OpenAI compatibility (issue #3):
    # silero-* / tts-1* names map to the loaded model -> debug,
    # WARNING only for genuinely unknown models
    model_level = model_notice_level(request.model)
    if model_level == "warning":
        logger.warning(f"Model '{request.model}' not supported by Silero, using default")
    elif model_level == "debug":
        logger.debug(f"Model '{request.model}' maps to the loaded Silero model, using default")
    
    # Validate speed range (issue #2); applied later via ffmpeg atempo.
    # Raised here (before the generation try-block) so out-of-range values
    # return 400 instead of being swallowed into a 500.
    try:
        speed = validate_speed(request.speed)
    except ValueError:
        raise HTTPException(status_code=400, detail=SPEED_RANGE_ERROR)
    
    if request.instructions:
        logger.debug(f"Instructions not supported by Silero, ignoring: {request.instructions}")
    
    if request.api_key:
        logger.debug("API key not required for local Silero server, ignoring")
    
    # Clean ellipses
    text = request.input.replace("*","")
    
    # Strip SSML tags if present
    import re
    text = re.sub(r'<[^>]+>', '', text)
    
    # Validate input length (prevent DoS) - OpenAI limit is 4096
    if len(text) > 4096:
        raise HTTPException(status_code=400, detail="Input text too long (max 4096 characters)")
    
    try:
        audio_path = tts_service.generate(voice, text, speed=speed)
        
        # Determine output format
        response_format = request.response_format or "mp3"
        
        # response_format=pcm -> real raw PCM per OpenAI spec
        # (24kHz s16le mono, headerless; resampled from service.sample_rate)
        if response_format == "pcm":
            pcm_bytes = render_pcm(audio_path)
            import shutil
            shutil.rmtree(audio_path.parent, ignore_errors=True)
            return Response(
                content=pcm_bytes,
                media_type=PCM_CONTENT_TYPE,
                headers={
                    "X-Sample-Rate": str(PCM_SAMPLE_RATE),
                    "Content-Disposition": "attachment; filename=speech.pcm",
                },
            )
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
        
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8001)
