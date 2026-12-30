"""Chinese front end for tiny-voca (front-end version zh-1).

Pipeline: Unicode/punctuation normalization and unsupported-symbol handling ->
number normalization (cn2an; years read digit by digit) -> jieba segmentation
-> pypinyin initial/final per character -> erhua merge -> tone sandhi
(third-tone runs, yi, bu) -> tokens.

A token is one initial or one final. Tone is a parallel feature carried on
the final token (0 = no tone on this token, 1-4 = tone, 5 = neutral tone),
mirroring how the English front end carries lexical stress. Word boundaries
(jieba words) are marked with <sp>, punctuation is its own token, and the
sequence is wrapped in <bos>/<eos>, exactly like the English tokenize().
"""
import re
import unicodedata

import cn2an
import jieba
from pypinyin import pinyin, Style

NEUTRAL = 5

ZH_PUNCTUATION = ('，', '。', '？', '！', '；', '：', '、', '…', '—', '·',
                  '「', '」', '『', '』', '（', '）', '《', '》')
ZH_INITIALS = ('b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h',
               'j', 'q', 'x', 'zh', 'ch', 'sh', 'r', 'z', 'c', 's')
ZH_FINALS_BASE = ('a', 'o', 'e', 'ai', 'ei', 'ao', 'ou', 'an', 'en', 'ang',
                  'eng', 'ong', 'er', 'i', 'ia', 'ie', 'iao', 'iou', 'ian',
                  'in', 'iang', 'ing', 'iong', 'u', 'ua', 'uo', 'uai', 'uei',
                  'uan', 'uen', 'uang', 'ueng', 'ü', 'üe', 'üan', 'ün')
ZH_FINALS_ERHUA = tuple(f + 'r' for f in ZH_FINALS_BASE if f != 'er')
ZH_FINALS = ZH_FINALS_BASE + ZH_FINALS_ERHUA
ZH_PHONES = ZH_INITIALS + ZH_FINALS
ZH_VOICELESS = frozenset(('p', 't', 'k', 'f', 's', 'sh', 'x', 'h', 'c', 'ch'))

_PUNCT_SET = frozenset(ZH_PUNCTUATION)
_ASCII_PUNCT = {
    ',': '，', '.': '。', '?': '？', '!': '！', ';': '；', ':': '：',
    '(': '（', ')': '）', '-': '—', '–': '—', '―': '—',
}
# The checkpoint was trained with the corner quotes already in ZH_PUNCTUATION,
# so map the mainland curly quotes to their traditional counterparts.
_CURLY_QUOTES = str.maketrans({'“': '「', '”': '」', '‘': '『', '’': '』'})
_BREAK = '\x00'
_CJK = r'\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'

# Word-level reading overrides (exception dictionary).
OVERRIDES = {
    '我们': [('', 'uo', 3), ('m', 'en', 5)],
    '谢谢': [('x', 'ie', 4), ('x', 'ie', 5)],
    '东西': [('d', 'ong', 1), ('x', 'i', 5)],
    '桌子': [('zh', 'uo', 1), ('z', 'i', 5)],
    '入行': [('r', 'u', 4), ('h', 'ang', 2)],
}

# 行 read xing by the dictionary but hang when it heads a group of people:
# <numeral>行人 (一行人, 三行人 is not idiomatic but 一行五人 is) — the flip
# triggers on 行 immediately followed by 人 with a numeral/quantifier before.
_HANG_PREV = frozenset('一二三四五六七八九十几数多两百千万')
def _hang_flip(syls):
    for i, s in enumerate(syls):
        if (s['char'] == '行' and s['initial'] == 'x' and s['final'] == 'ing'
                and 0 < i < len(syls) - 1):
            if syls[i - 1]['char'] == '入':
                s['initial'], s['final'] = 'h', 'ang'
                continue
            if syls[i - 1]['char'] not in _HANG_PREV:
                continue
            nxt = syls[i + 1]['char']
            nxt2 = syls[i + 2]['char'] if i + 2 < len(syls) else ''
            if nxt == '人' or (nxt in _HANG_PREV and nxt2 == '人'):
                s['initial'], s['final'] = 'h', 'ang'
    return syls


def _digitwise(s):
    return ''.join(cn2an.an2cn(d) if d.isdigit() else d for d in s)


def _number_to_cn(token):
    if (len(token) > 1 and token[0] == '0') or len(token) > 10:
        return _digitwise(token)
    try:
        return cn2an.an2cn(token)
    except Exception:
        return _digitwise(token)


def _decimal_to_cn(token):
    whole, frac = token.split('.', 1)
    if len(whole) > 10:
        return _digitwise(whole) + '点' + _digitwise(frac)
    try:
        return cn2an.an2cn(token)
    except Exception:
        return _digitwise(whole) + '点' + _digitwise(frac)


def _minute_to_cn(token):
    return _digitwise(token) if len(token) > 1 and token[0] == '0' else _number_to_cn(token)


def normalize_numbers(text):
    text = re.sub(r'[¥￥]\s*(\d+(?:,\d{3})*(?:\.\d+)?)',
                  lambda m: m.group(1).replace(',', '') + '元', text)
    text = re.sub(r'\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)',
                  lambda m: m.group(1).replace(',', '') + '美元', text)
    text = re.sub(r'(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:℃|°C|°c)',
                  lambda m: m.group(1).replace(',', '') + '摄氏度', text)

    def date_repl(m):
        year, month, day = m.group(1), int(m.group(2)), int(m.group(3))
        return _digitwise(year) + '年' + _number_to_cn(str(month)) + '月' + _number_to_cn(str(day)) + '日'

    text = re.sub(r'(?<!\d)(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?(?!\d)', date_repl, text)

    def time_repl(m):
        out = _number_to_cn(m.group(1)) + '点' + _minute_to_cn(m.group(2)) + '分'
        if m.group(3):
            out += _minute_to_cn(m.group(3)) + '秒'
        return out

    text = re.sub(r'(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)', time_repl, text)
    text = re.sub(r'(\d+(?:,\d{3})*(?:\.\d+)?)\s*%',
                  lambda m: '百分之' + (_decimal_to_cn(m.group(1).replace(',', ''))
                                       if '.' in m.group(1) else _number_to_cn(m.group(1).replace(',', ''))), text)
    text = re.sub(r'(?<!\d)(\d{4})年', lambda m: _digitwise(m.group(1)) + '年', text)
    text = re.sub(r'(?<!\d)(\d+)/(\d+)(?!\d)',
                  lambda m: _number_to_cn(m.group(2)) + '分之' + _number_to_cn(m.group(1)), text)
    text = re.sub(r'(\d+(?:\.\d+)?)\s*[-~～]\s*(\d+(?:\.\d+)?)', r'\1至\2', text)
    text = re.sub(r'(?<![\d.])-(\d+(?:\.\d+)?)', r'负\1', text)
    text = re.sub(r'(?<!\d)(\d{1,3}(?:,\d{3})+)(\.\d+)?(?!\d)',
                  lambda m: m.group(1).replace(',', '') + (m.group(2) or ''), text)
    text = re.sub(r'(?<!\d)(\d+\.\d+)', lambda m: _decimal_to_cn(m.group(0)), text)
    text = re.sub(r'\d+', lambda m: _number_to_cn(m.group(0)), text)
    return text


def _is_cjk(char):
    code = ord(char)
    return (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF)


def normalize_text(text):
    """Normalise common input forms and handle characters the model cannot read.
    Full-width forms, numbers, dates, times, units and ASCII punctuation are
    converted to the Chinese front end's conventions; curly quotes are mapped to
    the corner quotes used by the training corpus. Emoji and other unsupported
    characters between readable text become a short pause, while leading,
    trailing and zero-width ones are dropped."""
    text = unicodedata.normalize('NFKC', text).translate(_CURLY_QUOTES)
    text = re.sub(r'\.{2,}', '…', text)
    text = normalize_numbers(text)
    out = []
    for char in text:
        if char in _PUNCT_SET:
            out.append(char)
        elif char in _ASCII_PUNCT:
            out.append(_ASCII_PUNCT[char])
        elif _is_cjk(char):
            out.append(char)
        elif char.isspace():
            out.append(' ')
        elif unicodedata.category(char) == 'Cf':
            continue
        else:
            out.append(_BREAK)
    marked = re.sub(r'\x00(?: *\x00)+', _BREAK, ''.join(out))
    marked = re.sub(rf'(?<=[{_CJK}]) *{_BREAK} *(?=[{_CJK}])', '，', marked)
    marked = re.sub(r' *\x00 *', '', marked)
    return re.sub(r'\s+', ' ', marked).strip()


def _split_final(final_with_tone):
    m = re.search(r'([1-4])$', final_with_tone)
    if m:
        return final_with_tone[:-1], int(m.group(1))
    return final_with_tone, NEUTRAL


def _word_syllables(word):
    if word in OVERRIDES:
        chars = list(word)
        return [{'char': chars[i] if i < len(chars) else '', 'initial': ini,
                 'final': fin, 'tone': tone}
                for i, (ini, fin, tone) in enumerate(OVERRIDES[word])]
    ini = pinyin(word, style=Style.INITIALS, strict=True, heteronym=False)
    fin = pinyin(word, style=Style.FINALS_TONE3, strict=True, heteronym=False)
    if len(ini) != len(fin) or len(ini) != len(word):
        return [{'char': c, 'initial': None, 'final': None, 'tone': 0} for c in word]
    out = []
    for c, (i1,), (f1,) in zip(word, ini, fin):
        base, tone = _split_final(f1)
        base = base.replace('v', 'ü')
        if (i1 not in ZH_INITIALS and i1 != '') or base not in ZH_FINALS_BASE:
            out.append({'char': c, 'initial': None, 'final': None, 'tone': 0})
        else:
            out.append({'char': c, 'initial': i1, 'final': base, 'tone': tone})
    return out


def _sandhi(syls):
    i = 0
    while i < len(syls):
        if syls[i]['tone'] == 3:
            j = i
            while j < len(syls) and syls[j]['tone'] == 3:
                j += 1
            if j - i >= 2:
                for k in range(i, j - 1):
                    syls[k]['tone'] = 2
            i = j
        else:
            i += 1
    for idx, s in enumerate(syls):
        nxt = syls[idx + 1]['tone'] if idx + 1 < len(syls) else None
        prev_char = syls[idx - 1]['char'] if idx > 0 else ''
        if s['char'] == '一':
            if prev_char == '第' or nxt is None:
                s['tone'] = 1
            elif nxt == 4:
                s['tone'] = 2
            elif nxt in (1, 2, 3, 5):
                s['tone'] = 4
        elif s['char'] == '不':
            s['tone'] = 2 if nxt == 4 else 4
    return syls


def zh_items(text):
    """Structured phonemization used by both zh_phonemize and the zh
    annotation layer. Returns a list of items in reading order:
      ('char', char, [(symbol, stress), ...])  one Han character's tokens
      ('erhua', char, [])                      儿 merged into the previous char
      ('punct', char)                          punctuation token
      ('sp',)                                  jieba word boundary
    Sandhi is already applied to the stresses."""
    text = normalize_text(text)
    raw = []  # ('syl', syllable) | ('punct', char) | ('sp',)
    first_word = True
    for word in jieba.cut(text):
        if not word.strip():
            continue
        if all(c in _PUNCT_SET for c in word):
            for c in word:
                raw.append(('punct', c))
            first_word = True
            continue
        if not first_word:
            raw.append(('sp',))
        first_word = False
        syls = _word_syllables(word)
        merged = []
        for s in syls:
            if (s['char'] == '儿' and merged and len(word) > 1
                    and merged[-1]['initial'] is not None):
                merged[-1]['final'] = merged[-1]['final'] + 'r'
                merged[-1]['erhua'] = True
                continue
            merged.append(s)
        for s in merged:
            if s['initial'] is not None:
                raw.append(('syl', s))
    _hang_flip([rest[0] for kind, *rest in raw if kind == 'syl'])
    # sandhi per punctuation-delimited segment
    seg = []
    for kind, *rest in raw:
        if kind == 'syl':
            seg.append(rest[0])
        elif kind == 'punct':
            _sandhi(seg)
            seg = []
    _sandhi(seg)
    items = []
    for kind, *rest in raw:
        if kind == 'sp':
            items.append(('sp',))
        elif kind == 'punct':
            items.append(('punct', rest[0]))
        else:
            s = rest[0]
            toks = []
            if s['initial']:
                toks.append((s['initial'], 0))
            toks.append((s['final'].replace('v', 'ü'), s['tone']))
            items.append(('char', s['char'], toks))
            if s.get('erhua'):
                items.append(('erhua', '儿', []))
    return items


def zh_phonemize(text, specials, symbol_to_id):
    """Returns (symbols, ids, stress, unknown) in tiny_voca.text's shape,
    without BOS/EOS: the caller's tokenize step adds them. Word pieces are
    separated by '<sp>' symbols in the returned list."""
    pad, bos, eos, sp, unk = specials
    symbols, stress, unknown = [], [], []
    for item in zh_items(text):
        kind = item[0]
        if kind == 'sp':
            if symbols and symbols[-1] != sp:
                symbols.append(sp)
                stress.append(0)
        elif kind == 'punct':
            if symbols and symbols[-1] != item[1]:
                symbols.append(item[1])
                stress.append(0)
        elif kind == 'char':
            for symbol, tone in item[2]:
                if symbol == '<unk>':
                    unknown.append(item[1])
                symbols.append(symbol)
                stress.append(tone)
        # 'erhua' items carry no tokens of their own
    return symbols, stress, unknown
