"""OpenAI-compatible HTTP server for tiny-voca-zh.

Start it with:

    python -m tiny_voca.server --host 127.0.0.1 --port 22088

The main endpoint is `POST /v1/audio/speech` with the OpenAI speech request
fields (`model`, `input`, `voice`, `response_format`, `speed`). The browser
demo is served at `/`, and `/v1/models`, `/v1/voices` and `/health` are
provided for clients that expect them.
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
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from .infer import VOICE_ALIASES, load_model as load_tts_model, resolve_voice, speak_text
from .text import NothingToPronounce

MODEL_ID = "tiny-voca-zh"
VOICES = {
    "female": {"id": "female", "name": "Female", "description": "Female Mandarin voice", "speaker": "F"},
    "male": {"id": "male", "name": "Male", "description": "Male Mandarin voice", "speaker": "M"},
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
    speaker_to_id = {info["speaker"]: voice_id for voice_id, info in VOICES.items()}
    try:
        speaker = resolve_voice(voice, tuple(speaker_to_id))
    except ValueError:
        aliases = [alias for alias in VOICE_ALIASES if alias not in VOICES]
        raise ValueError(
            f"Unsupported voice: {voice!r}. Available voices: {', '.join(VOICES)} "
            f"(aliases: {', '.join(aliases)})."
        ) from None
    return speaker_to_id[speaker]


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
    voice: str = "female"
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
    version="0.1.0",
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


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(WEB_UI)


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


@app.get("/v1/voices")
@app.get("/v1/audio/voices")
def list_voices(legacy: bool = False):
    voice_list = list(VOICES.values())
    if legacy:
        return {"voices": [voice["id"] for voice in voice_list]}
    public = [
        {key: value for key, value in voice.items() if key != "speaker"}
        for voice in voice_list
    ]
    return {"voices": public, "default_voice": "female"}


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
    with _infer_lock:
        try:
            wave, _spoken = speak_text(
                model, request.input, voice,
                speed=request.speed,
                pitch_shift=request.pitch_shift,
                pitch_range=request.pitch_range,
            )
        except NothingToPronounce as error:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"No readable Chinese text in input: {error}. "
                    "Emoji, punctuation or non-Chinese text cannot be spoken."
                ),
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


WEB_UI = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tiny-voca-zh 中文语音合成</title>
<style>
  :root { color-scheme: light dark; --accent: #d9663a; --bg: #f7f4ef; --panel: #fffdf9; --ink: #2c2620; --muted: #7b7065; --line: #e8e0d5; }
  @media (prefers-color-scheme: dark) { :root { --bg: #1b1814; --panel: #26211c; --ink: #f3ece2; --muted: #b3a79a; --line: #3b332b; } }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
  main { max-width: 780px; margin: 0 auto; padding: 40px 20px 64px; }
  h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }
  p.sub { margin: 0 0 24px; color: var(--muted); }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 20px; box-shadow: 0 8px 30px rgba(0,0,0,.06); }
  textarea { width: 100%; min-height: 150px; resize: vertical; padding: 14px; border-radius: 10px; border: 1px solid var(--line); background: transparent; color: var(--ink); font: inherit; line-height: 1.6; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 16px; align-items: end; }
  label { display: grid; gap: 6px; font-size: 13px; color: var(--muted); }
  select, input[type=range] { accent-color: var(--accent); }
  select { padding: 8px 10px; border-radius: 8px; border: 1px solid var(--line); background: var(--panel); color: var(--ink); font: inherit; }
  input[type=range] { width: 150px; }
  button { margin-left: auto; padding: 11px 22px; border: 0; border-radius: 10px; background: var(--accent); color: #fff; font: inherit; font-weight: 600; cursor: pointer; }
  button:disabled { opacity: .55; cursor: wait; }
  .out { margin-top: 18px; display: none; gap: 12px; align-items: center; flex-wrap: wrap; }
  .out.show { display: flex; }
  audio { width: 100%; }
  .status { margin-top: 12px; min-height: 1.4em; font-size: 14px; color: var(--muted); white-space: pre-wrap; }
  .status.error { color: #c0392b; }
  a.dl { color: var(--accent); font-size: 14px; }
  footer { margin-top: 18px; font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<main>
  <h1>tiny-voca-zh</h1>
  <p class="sub">4.5M 参数中文语音合成 · 24 kHz · 两个音色（female / male）</p>
  <div class="card">
    <textarea id="text" placeholder="输入中文文本，支持标点、数字和长文本自动切分…">你好，欢迎使用 tiny-voca-zh 中文语音合成服务。今天的天气非常好，阳光洒在窗台上。</textarea>
    <div class="row">
      <label>音色
        <select id="voice">
          <option value="female">female · 女声</option>
          <option value="male">male · 男声</option>
        </select>
      </label>
      <label>语速 <span id="speedVal">1.0</span>×
        <input id="speed" type="range" min="0.5" max="2" step="0.1" value="1">
      </label>
      <label>格式
        <select id="format">
          <option value="wav">wav</option>
          <option value="mp3">mp3</option>
          <option value="opus">opus</option>
          <option value="flac">flac</option>
          <option value="aac">aac</option>
          <option value="pcm">pcm</option>
        </select>
      </label>
      <button id="go">生成语音</button>
    </div>
    <div class="out" id="out">
      <audio id="player" controls></audio>
      <a id="download" class="dl" download>下载音频</a>
    </div>
    <div id="status" class="status"></div>
  </div>
  <footer>接口：POST <code>/v1/audio/speech</code> · 文档：<a href="/docs">/docs</a> · 模型列表：<a href="/v1/models">/v1/models</a></footer>
</main>
<script>
const $ = (id) => document.getElementById(id);
const speed = $("speed");
speed.addEventListener("input", () => $("speedVal").textContent = Number(speed.value).toFixed(1));
let currentUrl = null;
$("go").addEventListener("click", async () => {
  const text = $("text").value.trim();
  const status = $("status");
  if (!text) { status.textContent = "请输入要朗读的文本。"; status.className = "status error"; return; }
  $("go").disabled = true;
  status.textContent = "正在生成…";
  status.className = "status";
  try {
    const resp = await fetch("/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "tiny-voca-zh",
        input: text,
        voice: $("voice").value,
        speed: Number(speed.value),
        response_format: $("format").value,
      }),
    });
    if (!resp.ok) {
      let message = resp.status + " " + resp.statusText;
      try { const data = await resp.json(); message = data.error?.message || message; } catch (_) {}
      throw new Error(message);
    }
    const blob = await resp.blob();
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    currentUrl = URL.createObjectURL(blob);
    const fmt = $("format").value;
    $("player").src = currentUrl;
    $("download").href = currentUrl;
    $("download").download = "speech." + fmt;
    $("out").classList.add("show");
    const duration = resp.headers.get("X-Audio-Duration");
    status.textContent = duration ? "生成完成，时长 " + Number(duration).toFixed(2) + " 秒" : "生成完成";
    $("player").play().catch(() => {});
  } catch (err) {
    status.textContent = "生成失败：" + err.message;
    status.className = "status error";
  } finally {
    $("go").disabled = false;
  }
});
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="OpenAI-compatible HTTP server for tiny-voca-zh")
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
