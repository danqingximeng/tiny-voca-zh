import argparse
import os
from pathlib import Path
import re
import torch
from .config import CHECKPOINT_FORMAT, Config
from .model import TinyVoca, UtteranceTooLong
from .text import (FRONTEND_VARIABLE, FRONTENDS, NothingToPronounce, frontend,
                   frontend_fingerprint, phonemize, set_frontend)

# The loudest sample of the audio that ``speak_text`` and the command return.
PEAK = 0.99
# Utterances longer than this many phoneme tokens are split before synthesis:
# the model was trained on sentences and quality drops sharply on long inputs.
DEFAULT_CHUNK_TOKENS = 100
NOTHING_TO_READ = "nothing in the text could be read (only unsupported characters or punctuation)"
VOICE_ALIASES = {
    "female": "F",
    "f": "F",
    "女": "F",
    "女声": "F",
    "male": "M",
    "m": "M",
    "男": "M",
    "男声": "M",
}
_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")    # JavaScript's \s, which the demo uses, takes U+FEFF too
_LINES = re.compile(r"\r\n|\r|\n")
_ZH_END = re.compile(r"[。！？]+[」』”’）》]*")
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])""")
_NOT_AN_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
                         re.IGNORECASE | re.ASCII)
_CLAUSE = re.compile(r"[^，、；：,;:—]+[，、；：,;:—]*|[，、；：,;:—]+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’」』）》)]»"                          # these may stand after the last mark: She said "go!"
_MARKS = tuple(".!?…,;:。！？；，：、")


def load_model(path, device="cpu", check_frontend=True):
    """``check_frontend=False`` lets a checkpoint speak tokens of the other
    front end (same inventory, slightly different conventions): for listening
    tests of the new phonemizer before the model is retrained on it."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format: byte-token checkpoints (format 2-3) cannot be used with this code")
    if check_frontend and state["frontend"]["fingerprint"] != frontend_fingerprint():
        raise ValueError("checkpoint was trained with a different phoneme inventory/front end")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def resolve_voice(voice, speakers):
    """Map a voice name or alias to one of the checkpoint's speaker names."""
    name = str(voice).strip()
    if name in speakers:
        return name
    lowered = name.lower()
    for speaker in speakers:
        if speaker.lower() == lowered:
            return speaker
    target = VOICE_ALIASES.get(lowered)
    if target in speakers:
        return target
    aliases = [alias for alias, speaker in VOICE_ALIASES.items() if speaker in speakers]
    hint = f" (aliases: {', '.join(aliases)})" if aliases else ""
    raise ValueError(
        f"Unsupported voice: {voice!r}. Available voices: {', '.join(speakers)}{hint}"
    )


def match_frontend(path):
    """Select the front end the checkpoint was trained with."""
    wanted = torch.load(path, map_location="cpu", weights_only=True)["frontend"]["fingerprint"]
    for name in FRONTENDS:
        set_frontend(name)
        try:
            if frontend_fingerprint() == wanted:
                return name
        except ImportError:
            continue
    set_frontend(FRONTENDS[0])
    return None


def _split_zh_sentences(line):
    """Split a line after Chinese sentence-ending marks, keeping trailing
    closing quotes/brackets with the sentence."""
    parts, start = [], 0
    for match in _ZH_END.finditer(line):
        piece = line[start:match.end()].strip()
        if piece:
            parts.append(piece)
        start = match.end()
    tail = line[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def sentences(text):
    """The sentences of ``text``, split on newlines, Chinese sentence-ending
    punctuation (。！？), and English sentence punctuation without breaking after
    titles, initials or inside numbers."""
    parts = []
    for line in _LINES.split(text):
        line = _SPACE.sub(" ", line).strip()
        if not line:
            continue
        for segment in _split_zh_sentences(line):
            current = ""
            for piece in _SENTENCE_END.split(segment):
                current = f"{current} {piece}" if current else piece
                if not _NOT_AN_END.search(current):
                    parts.append(current)
                    current = ""
            if current:
                parts.append(current)
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text):
    """``text`` with a full stop added when it ends without a mark. Before a
    final mark the voice lengthens the last syllable and lets the sound fall;
    without one the audio breaks off. A face or another sign after the last
    word is no mark ("see you :)"), a comma or a colon is one."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in _MARKS
    else:
        marked = any(char in _MARKS for char in last)
    return text if marked else body + "."


def _phones_or_none(text):
    if not text or not text.strip():
        return None
    try:
        return phonemize(text)
    except NothingToPronounce:
        return None


def _phones_len(text):
    phones = _phones_or_none(text)
    return len(phones) if phones is not None else 0


def _word_tokens(text):
    if frontend() == "zh":
        import jieba
        return jieba.lcut(text)
    return re.findall(r"\S+\s*", text)


def _greedy_join(units, limit):
    groups, current = [], ""
    for unit in units:
        candidate = current + unit
        if current and _phones_len(candidate) > limit:
            groups.append(current)
            current = unit
        else:
            current = candidate
    if current:
        groups.append(current)
    return groups


def _split_chars(text, limit):
    groups, current = [], ""
    for char in text:
        candidate = current + char
        if current and _phones_len(candidate) > limit:
            groups.append(current)
            current = char
        else:
            current = candidate
    if current:
        groups.append(current)
    return groups


def _split_to_limit(text, limit):
    """Split ``text`` into pieces of at most ``limit`` phoneme tokens,
    preferring punctuation and word boundaries. Pieces with nothing to pronounce
    are dropped."""
    text = text.strip()
    phones = _phones_or_none(text)
    if phones is None:
        return []
    if len(phones) <= limit:
        return [text]
    clauses = _CLAUSE.findall(text)
    if len(clauses) > 1:
        grouped = _greedy_join(clauses, limit)
        if len(grouped) > 1 or _phones_len(grouped[0]) < len(phones):
            out = []
            for group in grouped:
                out.extend(_split_to_limit(group, limit))
            return out
    words = _word_tokens(text)
    if len(words) > 1:
        grouped = _greedy_join(words, limit)
        if len(grouped) > 1 or _phones_len(grouped[0]) < len(phones):
            out = []
            for group in grouped:
                if _phones_len(group) <= limit:
                    if _phones_or_none(group) is not None:
                        out.append(group.strip())
                else:
                    out.extend(_split_to_limit(group, limit))
            return out
    pieces = _split_chars(text, limit)
    return [piece.strip() for piece in pieces if _phones_or_none(piece) is not None]


def _split_for_retry(text, limit):
    phones = _phones_or_none(text)
    if phones is None:
        return []
    target = max(2, len(phones) // 2)
    parts = _split_to_limit(text, min(limit - 1, target))
    if len(parts) <= 1 and len(text) > 1:
        half = max(1, len(text) // 2)
        parts = [text[:half], text[half:]]
    return [part for part in parts if part.strip()] if len(parts) > 1 else []


def chunk_text(text, max_tokens):
    """Split text into utterances of at most ``max_tokens`` phoneme tokens.
    Newlines and Chinese/English sentence marks define sentence boundaries first,
    then long sentences are split at clause punctuation, words and characters."""
    limit = max(2, int(max_tokens))
    chunks = []
    for line in _LINES.split(text):
        line = line.strip()
        if not line:
            continue
        for sentence in sentences(finished(line)):
            chunks.extend(_split_to_limit(sentence, limit))
    return chunks


def limit_peak(wave, peak=PEAK):
    """``wave`` scaled down as a whole when its loudest sample is above
    ``peak``; quieter audio is returned as it is. The model sometimes peaks
    above 1.0, and that clips when the audio is saved as 16-bit samples."""
    loudest = float(wave.abs().max()) if wave.numel() else 0.0
    return wave * (peak / loudest) if loudest > peak else wave


def _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range):
    """Phonemes -> (float waveform tensor, details): one call of the model."""
    speaker_name = resolve_voice(voice, model.config.speakers)
    device = next(model.parameters()).device
    tokens = torch.tensor([phones.ids], device=device)
    stress = torch.tensor([phones.stress], device=device)
    speaker = torch.tensor([model.config.speakers.index(speaker_name)], device=device)
    audio, lengths, details = model.synthesize(tokens, stress, torch.tensor([len(phones)], device=device), speaker, speed, pitch_shift, seed, pitch_range)
    if not torch.isfinite(audio).all():
        raise RuntimeError("model produced non-finite audio")
    return audio[0, :int(lengths[0])].cpu(), details


def speak(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0):
    """One utterance: text -> (float waveform tensor, phonemized text, details).
    Same front end as training. The audio is the model's output as it is and
    can peak above 1.0 (see ``limit_peak``). ``speak_text`` reads text of any
    length."""
    phones = phonemize(text)
    if len(phones) > model.config.max_tokens:
        raise ValueError("text is too long for one utterance; speak_text splits it into sentences")
    wave, details = _voice(model, phones, voice, speed, pitch_shift, seed, pitch_range)
    return wave, phones, details


def speak_text(model, text, voice, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0, peak=PEAK,
               max_tokens=None):
    """Text of any length -> (float waveform tensor, phonemized utterances).

    Text is split into utterances of at most ``max_tokens`` tokens (default
    ``DEFAULT_CHUNK_TOKENS``, well below the model's positional limit because
    quality degrades on very long utterances), preferring sentence and clause
    boundaries. A text that ends without a mark gets a full stop (``finished``).
    Unsupported characters are skipped by the Chinese front end; when nothing at
    all can be read, ``NothingToPronounce`` is raised. Utterances that still
    exceed the frame limit (for example at a very slow speed) are split further.
    The audio is scaled down as a whole when it peaks above
    ``peak``, so that it can be saved as 16-bit samples without clipping;
    ``peak=None`` returns the model's output as it is."""
    limit = max(12, min(int(max_tokens or DEFAULT_CHUNK_TOKENS), model.config.max_tokens))
    waves, spoken = [], []

    def read(piece):
        piece = piece.strip()
        if not piece:
            return
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) > limit:
            parts = _split_to_limit(piece, limit)
            if len(parts) == 1 and parts[0].strip() == piece:
                if len(phones) > model.config.max_tokens:
                    raise ValueError(f"text cannot be split into short enough utterances: {piece[:40]!r}")
            else:
                for part in parts:
                    read(part)
                return
        try:
            wave, _ = _voice(model, phones, voice, speed, pitch_shift, seed + len(waves), pitch_range)
        except UtteranceTooLong:
            parts = _split_for_retry(piece, limit)
            if not parts:
                raise ValueError(f"text is too long to speak even after splitting: {piece[:40]!r}")
            for part in parts:
                read(part)
            return
        waves.append(wave)
        spoken.append(phones)

    for piece in chunk_text(text, limit):
        read(piece)
    if not waves:
        raise NothingToPronounce(NOTHING_TO_READ)
    wave = torch.cat(waves)
    return (wave if peak is None else limit_peak(wave, peak)), spoken


def main():
    parser = argparse.ArgumentParser(description="Generate speech from a trained tiny-voca inference checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text of any length; it is read sentence by sentence")
    source.add_argument("--text-file", type=Path, help="Read the text from a file (UTF-8)")
    parser.add_argument("--voice", default="female",
                        help="Voice: female (aliases F, f, 女, 女声) or male (aliases M, m, 男, 男声)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pitch-shift", type=float, default=0, help="Added to log F0 (0.058 is about one semitone)")
    parser.add_argument("--pitch-range", type=float, default=1, help="Scale pitch movement around the utterance mean (1 = as predicted)")
    parser.add_argument("--max-chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS,
                        help="Maximum phoneme tokens per utterance before splitting long text")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--frontend", choices=FRONTENDS, help="Phonemizer (default: TINY_VOCA_FRONTEND, else the one the checkpoint was trained with)")
    parser.add_argument("--allow-frontend-mismatch", action="store_true",
                        help="Speak although the checkpoint was trained on the other front end's tokens")
    args = parser.parse_args()
    import soundfile as sf
    if args.frontend:
        set_frontend(args.frontend)
    elif FRONTEND_VARIABLE not in os.environ:
        match_frontend(args.checkpoint)
    model = load_model(args.checkpoint, args.device, check_frontend=not args.allow_frontend_mismatch)
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    try:
        raw, spoken = speak_text(model, text, args.voice, args.speed, args.pitch_shift,
                                 pitch_range=args.pitch_range, peak=None,
                                 max_tokens=args.max_chunk_tokens)
    except NothingToPronounce:
        parser.exit(1, f"{NOTHING_TO_READ}. No file was written.\n")
    wave = limit_peak(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Float samples, never above PEAK: a later conversion to 16-bit does not clip.
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="FLOAT")
    for phones in spoken:
        print(" ".join(phones.symbols))
    loudest = float(raw.abs().max())
    scaled = f", scaled down to {PEAK}" if wave is not raw else ""
    print(f"Saved {len(wave)/model.config.sample_rate:.2f}s in {len(spoken)} utterance{'s' if len(spoken) != 1 else ''}; peak={loudest:.4f}{scaled}")


if __name__ == "__main__":
    main()
