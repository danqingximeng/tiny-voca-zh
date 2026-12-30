import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import (
    chunk_text, finished, sentences, DEFAULT_CHUNK_TOKENS, DEFAULT_JOIN_TOKENS,
    _join_units, _with_boundary_pause,
)
from tiny_voca.text import NothingToPronounce, SYMBOL_TO_ID, phonemize
from tiny_voca.zh_text import normalize_text


class ChineseFrontendTests(unittest.TestCase):
    def test_unsupported_characters_never_crash(self):
        samples = [
            "你好👋世界！",
            "hello world",
            "😀😀",
            "こんにちは",
            "Привет",
            "你好\u200b世界",
            "「引号」和“引号”",
            "2026-12-29 12:30:45 100% ￥99.5",
            "3-5 1/2 -5℃",
            "𠮷 龘 㐀",
            "hello你好，world！",
            "仅标点！？。",
            "",
        ]
        for text in samples:
            try:
                result = phonemize(text)
            except NothingToPronounce:
                continue
            except ValueError:
                # empty/whitespace-only input
                self.assertTrue(not text.strip())
                continue
            self.assertEqual(result.unknown, ())
            self.assertTrue(all(symbol in SYMBOL_TO_ID for symbol in result.symbols))

    def test_normalization(self):
        self.assertEqual(normalize_text("1,234.56"), "一千二百三十四点五六")
        self.assertEqual(normalize_text("3:05"), "三点零五分")
        self.assertEqual(normalize_text("2026-12-29"), "二零二六年十二月二十九日")
        self.assertEqual(
            normalize_text("２０２６年１２月２９日，１００％。"),
            "二零二六年十二月二十九日，百分之一百。",
        )
        self.assertEqual(normalize_text("￥99.5"), "九十九点五元")
        self.assertEqual(normalize_text("3-5"), "三至五")
        self.assertEqual(normalize_text("1/2"), "二分之一")
        self.assertEqual(normalize_text("-5℃"), "负五摄氏度")
        self.assertEqual(normalize_text("ＡＩ技术"), "技术")
        self.assertEqual(normalize_text("１２３４５６７８９０１"), "一二三四五六七八九零一")

    def test_unsupported_symbols_and_curly_quotes(self):
        self.assertEqual(normalize_text("你好👋世界"), "你好，世界")
        self.assertEqual(normalize_text("你好👋👋世界"), "你好，世界")
        self.assertEqual(normalize_text("你好 👋 世界"), "你好，世界")
        self.assertEqual(normalize_text("我❤️你"), "我，你")
        self.assertEqual(normalize_text("✨你好✨"), "你好")
        self.assertEqual(normalize_text("今天天气真好☀️🌿"), "今天天气真好")
        self.assertEqual(normalize_text("你好👋，世界"), "你好，世界")
        self.assertEqual(normalize_text("你好，👋世界"), "你好，世界")
        self.assertEqual(normalize_text("你好！👋世界"), "你好！世界")
        self.assertEqual(normalize_text("你好\u200b世界"), "你好世界")
        self.assertEqual(normalize_text("这是个叫“鸟笼”的地方"), "这是个叫「鸟笼」的地方")
        self.assertEqual(normalize_text("他说：“‘你好’。”"), "他说：「『你好』。」")
        symbols = phonemize("你好👋世界").symbols
        self.assertIn("，", symbols)

    def test_sentences_and_finished(self):
        self.assertEqual(
            sentences("第一句。第二句！第三句？"),
            ["第一句。", "第二句！", "第三句？"],
        )
        self.assertEqual(
            sentences("他说：“你好。”然后走了。"),
            ["他说：“你好。”", "然后走了。"],
        )
        self.assertEqual(sentences("第一行\n第二行"), ["第一行", "第二行"])
        self.assertEqual(finished("你好"), "你好.")
        for marked in ("你好。", "你好！", "你好？", "你好，", "你好……", "「你好。」"):
            self.assertEqual(finished(marked), marked)

    def test_two_level_clause_chunking(self):
        self.assertEqual(DEFAULT_CHUNK_TOKENS, 100)
        self.assertEqual(DEFAULT_JOIN_TOKENS, 50)
        sentence = "井九心想自己就不应该怕伤了这个小姑娘主动撤了阵法。"
        self.assertEqual(chunk_text(sentence), [sentence])
        colon = "井九心想：自己就不应该怕伤了这个小姑娘主动撤了阵法。"
        self.assertEqual(
            chunk_text(colon),
            ["井九心想：", "自己就不应该怕伤了这个小姑娘主动撤了阵法。"],
        )
        self.assertEqual(chunk_text("你好，世界。"), ["你好，世界。"])
        long_sentence = (
            "他此时只是稍显焦虑，而没有带着各种发明设计跑路，"
            "单纯是因为觉得那位高级执事大概率不会发现这些秘密，"
            "且自己的头脑和来自另一个世界的知识对注重技术发展、"
            "发明创造的工匠教会还有利用价值。"
        )
        chunks = chunk_text(long_sentence)
        self.assertEqual("".join(chunks), long_sentence)
        self.assertEqual([len(phonemize(c)) for c in chunks], [58, 59, 64, 37])
        no_punct_sentence = long_sentence.replace("，", "").replace("、", "").replace("。", "")
        chunks = chunk_text(no_punct_sentence)
        self.assertEqual("".join(chunks), no_punct_sentence + ".")
        self.assertEqual([len(phonemize(c)) for c in chunks], [51, 54, 50, 60])

    def test_joining_units_soft_and_hard_limits(self):
        with patch("tiny_voca.infer._phones_len", lambda text: len(text)):
            def packed(*sizes):
                return [len(group) for group in _join_units(["啊" * n for n in sizes], 50, 100)]

            self.assertEqual(packed(25, 35, 59, 64, 37), [60, 59, 64, 37])
            self.assertEqual(packed(12, 13, 80, 20), [25, 80, 20])
            self.assertEqual(packed(12, 13, 40, 40, 20), [65, 60])
            self.assertEqual(packed(12, 13, 60, 20, 40), [25, 60, 60])

    def test_unpunctuated_chunks_get_boundary_pause(self):
        self.assertEqual(_with_boundary_pause("不会"), "不会,")
        self.assertEqual(_with_boundary_pause("不会，"), "不会，")
        self.assertIn("，", phonemize(_with_boundary_pause("不会")).symbols)

    def test_chunks_stay_within_limit(self):
        long_text = (
            "今天的天气非常好，阳光洒在窗台上，空气里有一股淡淡的花香。"
            "小明背着书包走进教室，看见同学们正在安静地读书。"
            "他轻轻坐到自己的位置上，拿出课本准备开始新的一天。"
        ) * 10
        chunks = chunk_text(long_text, DEFAULT_CHUNK_TOKENS)
        self.assertGreater(len(chunks), 5)
        for chunk in chunks:
            self.assertLessEqual(len(phonemize(chunk)), DEFAULT_CHUNK_TOKENS)
        no_punct = "今天的天气非常好阳光洒在窗台上空气里有一股淡淡的花香" * 10
        chunks = chunk_text(no_punct, DEFAULT_CHUNK_TOKENS)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(phonemize(chunk)), DEFAULT_CHUNK_TOKENS)
        self.assertGreater(len(phonemize("123456789012345678901234567890" * 5)), 1)
        self.assertEqual(chunk_text("😀😀！"), [])


if __name__ == "__main__":
    unittest.main()
