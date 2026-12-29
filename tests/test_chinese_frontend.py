import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import chunk_text, finished, sentences, DEFAULT_CHUNK_TOKENS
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
        self.assertEqual(normalize_text("你好👋世界"), "你好 世界")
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
        self.assertTrue(chunk_text("😀😀！", DEFAULT_CHUNK_TOKENS) == [])


if __name__ == "__main__":
    unittest.main()
