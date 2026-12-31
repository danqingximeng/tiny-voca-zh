"""OpenAI-compatible HTTP API for tiny-voca-zh.

Start it with:

    python -m tiny_voca.server --host 127.0.0.1 --port 22088

The main endpoint is `POST /v1/audio/speech` with the OpenAI speech request
fields (`model`, `input`, `voice`, `response_format`, `speed`). The voices
`zhf` and `zhm` map to the checkpoint speakers `F` and `M`; `女` and `男`
are accepted as aliases.
"""
import argparse
import asyncio
import io
import math
import os
import shutil
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path

# The Chinese front end must be selected before tiny_voca.text is imported.
os.environ["TINY_VOCA_FRONTEND"] = "zh"

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from .infer import load_model as load_tts_model, speak_text
from .text import NothingToPronounce, UncoveredText

MODEL_ID = "tiny-voca-zh"
DEFAULT_VOICE = "zhf"
VOICES = {
    "zhf": {"id": "zhf", "name": "zhf", "speaker": "F"},
    "zhm": {"id": "zhm", "name": "zhm", "speaker": "M"},
}
VOICE_ALIASES = {
    "zhf": "zhf",
    "zhm": "zhm",
    "女": "zhf",
    "男": "zhm",
}

CONTENT_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
}

_model_lock = threading.Lock()
_infer_lock = threading.Lock()
_model = None


def _checkpoint_path() -> Path:
    configured = os.environ.get("TINY_VOCA_CHECKPOINT")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path
    candidates = [
        Path.cwd() / "tiny-voca-zh.pt",
        Path(__file__).resolve().parents[2] / "tiny-voca-zh.pt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "tiny-voca-zh.pt was not found; pass --checkpoint or set TINY_VOCA_CHECKPOINT"
    )


def _device_name() -> str:
    configured = os.environ.get("TINY_VOCA_DEVICE", "").strip()
    if configured and configured != "auto":
        return configured
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = load_tts_model(str(_checkpoint_path()), _device_name())
    return _model


def _resolve_voice(voice: str) -> str:
    name = str(voice).strip()
    canonical = VOICE_ALIASES.get(name) or VOICE_ALIASES.get(name.lower())
    if canonical is None:
        raise ValueError(
            f"Unsupported voice: {voice!r}. Available voices: {', '.join(VOICES)} "
            f"(aliases: 女, 男)"
        )
    return canonical


def _max_input_chars() -> int:
    try:
        return max(1, int(os.environ.get("TINY_VOCA_MAX_INPUT_CHARS", "10000")))
    except ValueError:
        return 10000


def _error_response(status_code: int, message: str, *, param=None, code=None,
                    type_: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": type_, "param": param, "code": code}},
    )


def _pcm16(wave: torch.Tensor) -> np.ndarray:
    samples = np.clip(wave.detach().cpu().numpy(), -1.0, 1.0)
    return (samples * 32767.0).astype("<i2")


def _encode_audio(wave: torch.Tensor, sample_rate: int, fmt: str) -> bytes:
    pcm = _pcm16(wave)
    if fmt == "pcm":
        return pcm.tobytes()
    if fmt in ("wav", "flac"):
        buffer = io.BytesIO()
        sf.write(buffer, pcm, sample_rate, format=fmt.upper(), subtype="PCM_16")
        return buffer.getvalue()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(f"response_format {fmt!r} needs ffmpeg, which was not found in PATH")
    if fmt == "mp3":
        codec = ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"]
    elif fmt == "opus":
        codec = ["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"]
    else:  # aac
        codec = ["-c:a", "aac", "-b:a", "128k", "-f", "adts"]
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        *codec, "pipe:1",
    ]
    result = subprocess.run(command, input=pcm.tobytes(), capture_output=True,
                            check=False, timeout=120)
    if result.returncode != 0:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to encode {fmt}: {error}")
    return result.stdout


def _audio_chunks(data: bytes, size: int = 16384):
    for start in range(0, len(data), size):
        yield data[start:start + size]


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    input: str
    model: str = MODEL_ID
    voice: str = DEFAULT_VOICE
    response_format: str = "wav"
    speed: float = 1.0
    pitch_shift: float = 0.0
    pitch_range: float = 1.0
    stream: bool = False


@asynccontextmanager
async def _lifespan(app: FastAPI):
    await asyncio.to_thread(get_model)
    yield


app = FastAPI(
    title="tiny-voca-zh TTS",
    version="0.2.0",
    description="OpenAI-compatible Chinese text-to-speech API for tiny-voca-zh.",
    lifespan=_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def _validation_error(_request, exc: RequestValidationError):
    errors = exc.errors()
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ())[1:]) or None
        message = first.get("msg", "Invalid request")
        if location:
            message = f"{location}: {message}"
    else:
        location, message = None, "Invalid request"
    return _error_response(400, message, param=location)


@app.exception_handler(StarletteHTTPException)
async def _http_error(_request, exc: StarletteHTTPException):
    if isinstance(exc.detail, dict) and "error" in exc.detail:
        return JSONResponse(status_code=exc.status_code, content=exc.detail)
    return _error_response(
        exc.status_code, str(exc.detail),
        type_="server_error" if exc.status_code >= 500 else "invalid_request_error",
    )


@app.get("/health")
def health():
    model = get_model()
    device = str(next(model.parameters()).device)
    return {
        "status": "ok",
        "model": MODEL_ID,
        "device": device,
        "voices": list(VOICES),
        "sample_rate": model.config.sample_rate,
        "max_input_chars": _max_input_chars(),
    }


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "tiny-voca-zh",
            }
        ],
    }


@app.get("/v1/audio/voices")
def list_voices(legacy: bool = False):
    voice_list = [{"id": voice["id"], "name": voice["name"]} for voice in VOICES.values()]
    if legacy:
        return {"voices": [voice["id"] for voice in voice_list]}
    return {"voices": voice_list, "default_voice": DEFAULT_VOICE}


@app.post("/v1/audio/speech")
def create_speech(request: SpeechRequest):
    if not request.input or not request.input.strip():
        raise HTTPException(status_code=400, detail="input must not be empty")
    if len(request.input) > _max_input_chars():
        raise HTTPException(
            status_code=400,
            detail=f"input is too long (max {_max_input_chars()} characters)",
        )
    try:
        voice = _resolve_voice(request.voice)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    fmt = (request.response_format or "").strip().lower()
    if fmt not in CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported response_format: {request.response_format!r}. "
                f"Supported: {', '.join(CONTENT_TYPES)}"
            ),
        )
    if not math.isfinite(request.speed) or not 0.25 <= request.speed <= 4.0:
        raise HTTPException(status_code=400, detail="speed must be between 0.25 and 4")
    if not math.isfinite(request.pitch_shift):
        raise HTTPException(status_code=400, detail="pitch_shift must be finite")
    if not math.isfinite(request.pitch_range) or not 0.0 <= request.pitch_range <= 3.0:
        raise HTTPException(status_code=400, detail="pitch_range must be between 0 and 3")

    model = get_model()
    speaker = VOICES[voice]["speaker"]
    with _infer_lock:
        try:
            wave, _spoken = speak_text(
                model, request.input, speaker,
                speed=request.speed,
                pitch_shift=request.pitch_shift,
                pitch_range=request.pitch_range,
            )
        except UncoveredText as error:
            spans = "、".join(error.spans)
            raise HTTPException(
                status_code=400,
                detail=f"Input contains text that cannot be pronounced: {spans}",
            ) from error
        except NothingToPronounce as error:
            raise HTTPException(
                status_code=400,
                detail=f"No readable Chinese text in input: {error}",
            ) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"Speech generation failed: {error}") from error
    try:
        audio = _encode_audio(wave, model.config.sample_rate, fmt)
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    headers = {
        "X-Sample-Rate": str(model.config.sample_rate),
        "X-Voice": voice,
        "X-Audio-Duration": f"{len(wave) / model.config.sample_rate:.3f}",
        "Cache-Control": "no-store",
    }
    if request.stream:
        return StreamingResponse(
            _audio_chunks(audio), media_type=CONTENT_TYPES[fmt], headers=headers
        )
    return Response(content=audio, media_type=CONTENT_TYPES[fmt], headers=headers)


def main():
    parser = argparse.ArgumentParser(description="OpenAI-compatible HTTP API for tiny-voca-zh")
    parser.add_argument("--checkpoint", type=Path, help="Path to tiny-voca-zh.pt")
    parser.add_argument("--device", help="cpu, cuda, cuda:0 or auto (default: auto)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22088)
    parser.add_argument("--max-input-chars", type=int, help="Maximum text length per request")
    args = parser.parse_args()
    if args.checkpoint:
        os.environ["TINY_VOCA_CHECKPOINT"] = str(args.checkpoint)
    if args.device:
        os.environ["TINY_VOCA_DEVICE"] = args.device
    if args.max_input_chars:
        os.environ["TINY_VOCA_MAX_INPUT_CHARS"] = str(args.max_input_chars)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
