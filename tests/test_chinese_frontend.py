import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import shorter
from tiny_voca.text import NothingToPronounce, normalize_text, phonemize, text_normalize


class ChineseFrontendTests(unittest.TestCase):
    def test_curated_emoji_still_spoken_as_words(self):
        cases = {
            "我❤️你": "我爱心你",
            "今天天气真好☀️": "今天天气真好晴",
            "你好😃世界": "你好笑脸世界",
            "你好👍世界": "你好赞世界",
        }
        for raw, spoken in cases.items():
            phones = phonemize(raw)
            self.assertEqual(phones.symbols, phonemize(spoken).symbols, raw)
            self.assertNotIn("，", phones.symbols, raw)
            self.assertEqual(phones.skipped, (), raw)

    def test_uncurated_emoji_becomes_one_pause(self):
        comma = phonemize("你好，世界").symbols
        for text in (
            "你好👋世界",
            "你好👋👋世界",
            "你好👋✨世界",
            "你好 👋 世界",
            "你好，👋世界",
            "你好👋，世界",
            "你好，👋，世界",
            "你好\n👋\n世界",
        ):
            phones = phonemize(text)
            self.assertEqual(phones.symbols, comma, text)
            self.assertEqual(phones.skipped, (), text)

        self.assertEqual(phonemize("你好！👋世界").symbols, phonemize("你好！世界").symbols)
        self.assertEqual(
            phonemize("你好👋😃世界").symbols,
            phonemize("你好，笑脸世界").symbols,
        )
        self.assertEqual(phonemize("✨你好✨").symbols, phonemize("你好").symbols)
        self.assertEqual(phonemize("你好👋").symbols, phonemize("你好").symbols)

    def test_duplicate_punctuation_removed(self):
        self.assertEqual(normalize_text("你好，，世界"), "你好，世界")
        self.assertEqual(normalize_text("你好。。世界"), "你好。世界")
        self.assertEqual(
            phonemize("你好，👋，世界").symbols,
            phonemize("你好，世界").symbols,
        )

    def test_newlines_stay_unchanged(self):
        phones = phonemize("你好\n世界")
        self.assertEqual(phones.symbols, phonemize("你好世界").symbols)
        self.assertNotIn("，", phones.symbols)

    def test_uncovered_content_is_skipped(self):
        phones = phonemize("你好 Привет 世界")
        self.assertEqual(phones.symbols, phonemize("你好 世界").symbols)
        self.assertEqual(set(phones.skipped), set("Привет"))
        self.assertEqual(phonemize("你好Ж世界").symbols, phonemize("你好世界").symbols)
        with self.assertRaises(NothingToPronounce):
            phonemize("Привет")

    def test_invisible_and_control_characters(self):
        phones = phonemize("你好\u200b世界")
        self.assertEqual(phones.symbols, phonemize("你好世界").symbols)
        self.assertEqual(phones.skipped, ())
        self.assertEqual(phonemize("你好\x01世界").skipped, ("\x01",))

    def test_temperature_ranges(self):
        cases = {
            "3-5℃": "三到五摄氏度",
            "3-5°C": "三到五摄氏度",
            "3 - 5 ℃": "三到五摄氏度",
            "-5--1℃": "负五到负一摄氏度",
            "3℃": "三摄氏度",
            "37.5°C": "三十七点五摄氏度",
            "3-5": "三到五",
            "3-5km": "三到五公里",
        }
        for raw, expected in cases.items():
            self.assertEqual(text_normalize(raw), expected, raw)
        self.assertEqual(phonemize("今天3-5℃").skipped, ())

    def test_shorter_splits_at_word_boundaries(self):
        self.assertEqual(shorter("我们热爱伟大的祖国"), ["我们热爱", "伟大的祖国"])
        self.assertEqual(shorter("今天天气真好"), ["今天天气", "真好"])
        self.assertEqual(shorter("你好，世界"), ["你好，", "世界"])
        self.assertEqual(shorter("你"), [])


if __name__ == "__main__":
    unittest.main()
