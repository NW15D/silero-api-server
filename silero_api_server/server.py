
import pathlib
import hmac
import os
import re
import xml.etree.ElementTree as ET
from fastapi import FastAPI, Response, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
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
        return FileResponse(
            audio,
            background=BackgroundTask(tts_service.cleanup, audio),
        )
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

# SSML support (issue #1)
SSML_TAGS = {"speak", "p", "s", "break", "prosody"}
SSML_AUTOWRAP_TAGS = {"break", "prosody"}
SSML_MAX_BREAK_MS = 5000
MAX_INPUT_CHARS = 4096
# Upper bound on raw SSML payload (with markup) checked before any parsing,
# so malformed multi-kilobyte payloads cannot burn CPU in the parser.
SSML_MAX_RAW_CHARS = MAX_INPUT_CHARS * 8
# XML namespace prefix is fixed by the spec and survives ElementTree parsing.
_XML_NAMESPACE = "http://www.w3.org/XML/1998/namespace"
_SSML_SPEAK_ROOT_RE = re.compile(r"^<speak(?=[\s/>])")
# Single quantifier around the optional '/' keeps the scan linear on inputs
# like '<' + ' ' * N (the old '<\s*/?\s*' backtracked quadratically).
_SSML_AUTOWRAP_RE = re.compile(r"<\s*/?(?:break|prosody)(?=[\s/>])", re.I)
_BREAK_TIME_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(ms|s)?$")


def _strip_tags(text: str) -> str:
    # [^<>]* cannot cross a tag boundary: linear in input size (no ReDoS on
    # long runs of '<' without '>').
    return re.sub(r"<[^<>]*>", "", text)


def _local_tag_name(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def prepare_text(raw: str):
    """Decide whether raw input is SSML and return (mode, prepared_text).

    SSML mode is selected when the text (after lstrip) starts with <speak,
    or when it uses pause/intonation markup (<break>/<prosody>) without a
    root element - then it is auto-wrapped into <speak>...</speak>.
    Anything else is plain text with tags stripped (legacy behavior).
    """
    # Shared raw cap for BOTH ssml and plain paths, checked before any regex
    # so oversized payloads never reach pattern matching or the XML parser.
    if len(raw) > SSML_MAX_RAW_CHARS:
        raise HTTPException(status_code=400, detail="Input text too long")

    if _SSML_SPEAK_ROOT_RE.match(raw.lstrip()):
        return "ssml", raw.strip()

    if _SSML_AUTOWRAP_RE.search(raw):
        return "ssml", f"<speak>{raw.strip()}</speak>"

    return "plain", _strip_tags(raw)


def validate_ssml(ssml: str) -> None:
    """Validate SSML markup with an XML parser: whitelist and break duration."""
    if len(ssml) > SSML_MAX_RAW_CHARS:
        raise HTTPException(status_code=400, detail="Input text too long")
    try:
        root = ET.fromstring(ssml)
    except ET.ParseError:
        raise HTTPException(status_code=400, detail="invalid SSML markup")

    total_ms = 0
    for elem in root.iter():
        raw_tag = elem.tag
        if not isinstance(raw_tag, str):
            # comments / processing instructions have callable tags
            continue
        if raw_tag.startswith("{"):
            # Clark notation ({urn:x}prosody): the original prefix is lost,
            # so such markup cannot be re-serialized into valid chunks.
            local = _local_tag_name(raw_tag)
            raise HTTPException(
                status_code=400,
                detail=f"SSML namespaces are not supported: <{local}>",
            )
        for attr_key in elem.attrib:
            if isinstance(attr_key, str) and attr_key.startswith("{"):
                ns, _, attr_local = attr_key[1:].partition("}")
                if ns != _XML_NAMESPACE:
                    raise HTTPException(
                        status_code=400,
                        detail=f"SSML namespaces are not supported: {attr_local}",
                    )
        name = _local_tag_name(raw_tag)
        if not name:
            continue
        if name not in SSML_TAGS:
            raise HTTPException(
                status_code=400,
                detail=f"SSML tag <{name}> is not supported. Allowed: {', '.join(sorted(SSML_TAGS))}",
            )
        if name == "break":
            time_value = None
            for attr_key, attr_val in elem.attrib.items():
                if _local_tag_name(attr_key) == "time":
                    time_value = attr_val
            if time_value is None:
                continue
            raw_time = time_value.strip().lower()
            unit_match = _BREAK_TIME_RE.match(raw_time)
            if not unit_match:
                raise HTTPException(status_code=400, detail=f"Invalid break time: '{raw_time}'")
            value = float(unit_match.group(1))
            unit = unit_match.group(2)
            if unit == "ms":
                total_ms += value
            elif unit == "s":
                total_ms += value * 1000
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid break time: '{raw_time}' (use s or ms)",
                )

    if total_ms > SSML_MAX_BREAK_MS:
        raise HTTPException(
            status_code=400,
            detail=f"Total break time {int(total_ms)}ms exceeds {SSML_MAX_BREAK_MS}ms",
        )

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
                audio_path = tts_service.generate(voice, text, ssml=True, speed=speed)
            except ValueError as e:
                if "use <s> sentences" in str(e):
                    raise HTTPException(status_code=400, detail=str(e))
                raise
        else:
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
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

if __name__ == "__main__":
    uvicorn.run(app,host="0.0.0.0",port=8001)
