import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.infer import resolve_voice
from tiny_voca.server import (
    MODEL_ID,
    SpeechRequest,
    VOICES,
    _resolve_voice,
    list_models,
    list_voices,
)


class VoiceAliasTests(unittest.TestCase):
    def test_resolve_voice(self):
        speakers = ("F", "M")
        for name in ("female", "F", "f", "女", "女声"):
            self.assertEqual(resolve_voice(name, speakers), "F")
        for name in ("male", "M", "m", "男", "男声"):
            self.assertEqual(resolve_voice(name, speakers), "M")
        with self.assertRaises(ValueError):
            resolve_voice("alloy", speakers)
        with self.assertRaises(ValueError):
            resolve_voice("nova", speakers)

    def test_server_voice_ids(self):
        self.assertEqual(list(VOICES), ["female", "male"])
        self.assertEqual(_resolve_voice("female"), "female")
        self.assertEqual(_resolve_voice("F"), "female")
        self.assertEqual(_resolve_voice("女声"), "female")
        self.assertEqual(_resolve_voice("male"), "male")
        self.assertEqual(_resolve_voice("M"), "male")
        self.assertEqual(_resolve_voice("男声"), "male")
        with self.assertRaises(ValueError):
            _resolve_voice("alloy")

    def test_list_voices_shape(self):
        data = list_voices()
        self.assertEqual([voice["id"] for voice in data["voices"]], ["female", "male"])
        self.assertEqual(data["default_voice"], "female")
        for voice in data["voices"]:
            self.assertNotIn("speaker", voice)
        legacy = list_voices(legacy=True)
        self.assertEqual(legacy, {"voices": ["female", "male"]})

    def test_model_field_is_unrestricted(self):
        self.assertEqual(MODEL_ID, "tiny-voca-zh")
        models = list_models()
        self.assertEqual(models["object"], "list")
        self.assertEqual([item["id"] for item in models["data"]], ["tiny-voca-zh"])
        request = SpeechRequest(input="你好", model="tts-1")
        self.assertEqual(request.model, "tts-1")
        self.assertEqual(SpeechRequest(input="你好").model, "tiny-voca-zh")


if __name__ == "__main__":
    unittest.main()
