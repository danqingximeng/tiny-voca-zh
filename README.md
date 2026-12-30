---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-to-speech
language:
  - zh
tags:
  - tts
  - text-to-speech
  - chinese
  - mandarin
  - fastspeech2
  - source-filter
  - tiny-voca
  - trained-from-scratch
model-index:
- name: tiny-voca-zh
  results:
  - task:
      type: text-to-speech
      name: Text-to-Speech
    dataset:
      type: tiny-voca-zh-heldout
      name: Held-out set (64 sentences, 2 x 32)
    metrics:
    - type: cer
      value: 2.16
      name: Character Error Rate (student, voices female+male)
    - type: cer
      value: 1.4
      name: Character Error Rate (teacher reference)

---

# tiny-voca-zh（tiny-voca 中文版）

A 4.5M-parameter Chinese text-to-speech model trained **from scratch** with the
[tiny-voca](https://github.com/n4ze3m/tiny-voca) architecture: a FastSpeech2-style
acoustic model with a built-in source-filter waveform synthesizer — text in,
24 kHz audio out, no separate neural vocoder. It has two fixed voices,
`female` and `male` (aliases of the checkpoint speaker keys `F` and `M`),
and reads Chinese text through a dedicated front end.

> Community language model of the tiny-voca family. This is **not** an official
> tiny-voca release.

| | |
|---|---|
| Parameters | 4,545,355 |
| Voices | `female` (`F`), `male` (`M`) |
| Output | 24 kHz mono |
| Input | Chinese text, via the bundled front end (115-symbol inventory) |
| Pretrained weights in the model | None (trained from scratch) |
| Teacher (data synthesis only) | `Qwen3-TTS-12Hz-1.7B`, Apache-2.0 |
| License | Apache-2.0 |

## Links

- Base project: https://github.com/n4ze3m/tiny-voca
- Upstream model: https://huggingface.co/n4ze3m/tiny-voca
- Teacher model: `Qwen3-TTS-12Hz-1.7B`, obtained via ModelScope and used only to
  synthesize the training audio; no teacher weights are contained in this model.

## Training

- **Data:** 22,298 designed Chinese sentences, rendered by the teacher into
  24,360 clips (~23.6 h, 24 kHz mono), then force-aligned and duration-calibrated.
- **Front end:** 115-symbol inventory built on cn2an + jieba + pypinyin, with
  tone/stress features and rule-based polyphone handling (`zh_text.py`, `zh_annotate.py`).
- **Recipe:** 120,000 steps in total (104k base training + 16k fine-tune on a
  focus subset), following the tiny-voca training recipe (`train.py`).
- **Evaluation:** fixed 64-sentence held-out set (2 × 32 sentences), scored with
  Paraformer ASR character error rate. Per-sentence results: `eval/cer_result.json`.

## Files

| File | Size | Contents |
|---|---:|---|
| `tiny-voca-zh.pt` | 18.2 MB | PyTorch weights, float32 (SHA256 `862293aaf5e97fdc8ed01d9d774603dc21e03d3642f188f651e20a92fbeef722`) |
| `config.json` | | Model settings (24 kHz, 115 symbols, speaker keys `F`/`M`) |
| `zh_config.json` | | Front-end annotation settings |
| `src/tiny_voca/` | | Full training / inference / export code |
| `samples/` | | One fixed sample per voice |
| `eval/cer_result.json` | | Per-sentence CER on the held-out set |
| `docs/PUBLISHING.md` | | Release and upload checklist |
| `manifest.json` | | SHA256 manifest of every file in this repository |

## Samples

One fixed sample per voice:

- Voice `female` (`F`): [sample_F.wav](samples/sample_F.wav)
- Voice `male` (`M`): [sample_M.wav](samples/sample_M.wav)

## Installation

With `uv`, one command installs the project and its CLI commands into an isolated
environment. `pyproject.toml` pins PyTorch to the CPU-only wheel index, so no CUDA
dependencies are downloaded:

```bash
uv tool install -e .
```

Run the command again after changing `pyproject.toml`.

For a virtual environment instead:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Plain `pip` does not read uv's index settings. To avoid CUDA wheels there, install
CPU-only PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Python inference

```python
import os
import sys
import soundfile as sf

sys.path.insert(0, "src")
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import load_model, speak_text, limit_peak

model = load_model("tiny-voca-zh.pt", "cuda")  # use "cpu" if no GPU
wave, _ = speak_text(model, "她在笔记本上写下一行字：明天会更好。", "female")
sf.write("out.wav", limit_peak(wave).numpy(), model.config.sample_rate, subtype="FLOAT")
```

## Command-line inference

```bash
PYTHONPATH=src TINY_VOCA_FRONTEND=zh python -m tiny_voca.infer \
  --checkpoint tiny-voca-zh.pt \
  --text "她在笔记本上写下一行字：明天会更好。" \
  --voice female \
  --device cuda \
  --output out.wav
```

Use `--voice male` for the male voice. Replace `--device cuda` with `--device cpu`
if no GPU is available. The CLI can also take `--text-file` for longer input.

| Option | Default | Meaning |
|---|---|---|
| `--voice` | `female` | `female` or `male` (aliases `F`/`M`, `f`/`m`, `女`/`男`, `女声`/`男声`) |
| `--speed` | 1.0 | Speaking rate |
| `--pitch-shift` | 0 | Added to log F0. 0.058 is about one semitone. |
| `--pitch-range` | 1.0 | Scales pitch movement around the utterance mean. |
| `--max-chunk-tokens` | 100 | Hard ceiling for packed chunks; longer unpunctuated clauses are split into words. |
| `--join-chunk-tokens` | 50 | Stop joining clauses or words once a chunk reaches this many tokens. |

## OpenAI-compatible API server

The repository includes a small OpenAI-compatible HTTP server:

```bash
# after `uv tool install -e .` (or set TINY_VOCA_CHECKPOINT=/path/to/tiny-voca-zh.pt)
tiny-voca-zh-server --host 127.0.0.1 --port 22088 --device cpu

# or from the repository root with dependencies installed:
PYTHONPATH=src python -m tiny_voca.server --host 127.0.0.1 --port 22088 --device cpu
```

Open <http://127.0.0.1:22088/> for a minimal browser demo, or use the
OpenAI-style endpoint:

```bash
curl -sS http://127.0.0.1:22088/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-voca-zh","input":"你好，欢迎使用。","voice":"female","response_format":"wav"}' \
  -o speech.wav
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:22088/v1", api_key="not-needed")
reply = client.audio.speech.create(
    model="tiny-voca-zh",
    voice="female",
    input="你好，欢迎使用 tiny-voca-zh。",
    response_format="wav",
)
open("speech.wav", "wb").write(reply.content)
```

- **Endpoint:** `POST /v1/audio/speech`; also `GET /v1/models` (lists the
  loaded model `tiny-voca-zh`), `GET /v1/voices` (and `GET /v1/audio/voices`),
  `GET /health`, `GET /docs`.
- **Request fields:** `input` (required), `voice` (`female` / `male`, default `female`),
  `response_format` (`wav`, `mp3`, `opus`, `aac`, `flac`, `pcm`; default `wav`),
  `speed` (0.25–4.0; default 1.0), `model` (accepted for OpenAI client
  compatibility and currently ignored; default `tiny-voca-zh`), plus optional
  `pitch_shift`, `pitch_range` and `stream`. Extra OpenAI fields are ignored.
- **Voices:** `female` / `male`, case-insensitive. Aliases `F`/`M`,
  `f`/`m`, `女`/`男` and `女声`/`男声` resolve to the checkpoint speakers
  `F`/`M`. OpenAI voice names such as `alloy` or `nova` are not accepted.
- **Formats:** `wav`, `flac` and raw 24 kHz 16-bit mono `pcm` work without
  extra tools; `mp3`, `opus` and `aac` use `ffmpeg` if it is on `PATH`.
- **Options:** `--checkpoint PATH` (or `TINY_VOCA_CHECKPOINT`), `--device cpu|cuda|auto`
  (or `TINY_VOCA_DEVICE`), `--host`, `--port`, `--max-input-chars` (or
  `TINY_VOCA_MAX_INPUT_CHARS`, default 10000).
- **Robust text handling:** long input is split at newlines and sentence marks.
  Clauses are joined until a chunk reaches 50 phoneme tokens (never above 100);
  a unit already at or above 50 stays on its own. An unpunctuated clause longer
  than 100 tokens is first split into words, then rejoined by the same rule
  (a tiny trailing word fragment is folded into the previous chunk while it
  still fits under 100). Unpunctuated split chunks get a trailing comma for
  synthesis so their final syllable stays audible. Full-width characters, ASCII punctuation,
  numbers, dates, times, percentages, fractions and `¥`/`$` prices are
  normalised to Chinese; curly quotes `“”‘’` are mapped to the corner quotes
  used in training. Unsupported symbols such as emoji between readable text
  become a short pause; leading, trailing and zero-width ones are dropped. If
  nothing pronounceable remains, the API returns a clear `400` error.

## Evaluation

The reported score comes from a fixed 64-sentence held-out set (2 × 32 sentences,
both voices), measured with Paraformer ASR and character error rate:

| Model | CER |
|---|---:|
| Student (`female`+`male`) | 2.16% |
| Student voice `female` | 2.52% |
| Student voice `male` | 1.80% |
| Teacher | 1.40% |

The detailed per-sentence JSON is in `eval/cer_result.json`.

## Known limitations

- The female voice can still render some “写下一行字”-style sentences slightly
  ambiguously (`xing` may lean toward `heng`/`hang`).
- The front-end avoids several dictionary-context weaknesses in training data,
  but some rare polyphone contexts remain imperfect.
- The model is a two-voice read-aloud TTS and does not support emotion/style
  control. Clauses are joined until reaching 50 phoneme tokens (hard ceiling
  100); an unpunctuated clause above 100 tokens is split into words and
  rejoined using the same limits. `speak_text` / `--max-chunk-tokens` /
  `--join-chunk-tokens` / `max_tokens` control this.
- The Chinese front end reads Chinese text. Unsupported symbols between readable
  text become short pauses, while leading/trailing and zero-width characters are
  dropped; full-width variants, common punctuation, curly quotes and number
  formats are normalised automatically. For English text use the upstream
  English model.
- All CER numbers are ASR-based measurements, not human word-by-word transcription.

## License and attribution

The model and accompanying code are released under Apache-2.0. The project is a
Chinese adaptation of [tiny-voca](https://github.com/n4ze3m/tiny-voca) by
Muhammed Nazeem and uses `Qwen3-TTS-12Hz-1.7B` as the teacher during data
synthesis. See `LICENSE` and `NOTICE.md`.

## Citation

```bibtex
@misc{tinyvocazh2026,
  title        = {tiny-voca-zh: a 4.5M-parameter Chinese text-to-speech model},
  author       = {tiny-voca-zh contributors},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/songLucasXXX/tiny-voca-zh}},
  note         = {Community Chinese model of the tiny-voca family}
}
```
