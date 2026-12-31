import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["TINY_VOCA_FRONTEND"] = "zh"

from tiny_voca.server import (
    DEFAULT_VOICE,
    MODEL_ID,
    SpeechRequest,
    VOICES,
    _resolve_voice,
    create_speech,
    list_models,
    list_voices,
)
from tiny_voca.text import NothingToPronounce, UncoveredText


class FakeModel:
    class Config:
        sample_rate = 24000

    config = Config()
    parameters = staticmethod(lambda: iter([torch.zeros(1)]))


class ServerTests(unittest.TestCase):
    def test_voice_names_and_aliases(self):
        self.assertEqual(DEFAULT_VOICE, "zhf")
        self.assertEqual(list(VOICES), ["zhf", "zhm"])
        self.assertEqual(VOICES["zhf"]["speaker"], "F")
        self.assertEqual(VOICES["zhm"]["speaker"], "M")
        for alias in ("zhf", "ZHF", "女"):
            self.assertEqual(_resolve_voice(alias), "zhf")
        for alias in ("zhm", "ZHM", "男"):
            self.assertEqual(_resolve_voice(alias), "zhm")
        for name in ("female", "male", "F", "M", "f", "m", "alloy", "nova"):
            with self.assertRaises(ValueError):
                _resolve_voice(name)

    def test_list_voices_shape(self):
        data = list_voices()
        self.assertEqual(data["default_voice"], "zhf")
        self.assertEqual(data["voices"], [
            {"id": "zhf", "name": "zhf"},
            {"id": "zhm", "name": "zhm"},
        ])
        self.assertEqual(list_voices(legacy=True), {"voices": ["zhf", "zhm"]})

    def test_model_field_is_unrestricted(self):
        self.assertEqual(MODEL_ID, "tiny-voca-zh")
        models = list_models()
        self.assertEqual(models["object"], "list")
        self.assertEqual([item["id"] for item in models["data"]], ["tiny-voca-zh"])
        request = SpeechRequest(input="你好", model="tts-1")
        self.assertEqual(request.model, "tts-1")
        self.assertEqual(SpeechRequest(input="你好").model, "tiny-voca-zh")
        self.assertEqual(SpeechRequest(input="你好").voice, "zhf")

    def test_speech_maps_voice_aliases_to_speakers(self):
        wave = torch.zeros(2400)
        cases = [("zhf", "F"), ("女", "F"), ("zhm", "M"), ("男", "M")]
        for voice, speaker in cases:
            with patch("tiny_voca.server.get_model", return_value=FakeModel()), \
                    patch("tiny_voca.server.speak_text", return_value=(wave, [])) as speak:
                response = create_speech(SpeechRequest(input="你好", voice=voice, response_format="wav"))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.media_type, "audio/wav")
            self.assertEqual(response.headers["x-voice"], voice if voice in VOICES else ("zhf" if voice == "女" else "zhm"))
            self.assertEqual(speak.call_args.args[2], speaker)

    def test_speech_errors(self):
        with self.assertRaises(HTTPException) as caught:
            create_speech(SpeechRequest(input="   "))
        self.assertEqual(caught.exception.status_code, 400)

        with self.assertRaises(HTTPException) as caught:
            create_speech(SpeechRequest(input="你好", voice="alloy"))
        self.assertEqual(caught.exception.status_code, 400)

        with self.assertRaises(HTTPException) as caught:
            create_speech(SpeechRequest(input="你好", response_format="ogg"))
        self.assertEqual(caught.exception.status_code, 400)

        with patch("tiny_voca.server.get_model", return_value=FakeModel()), \
                patch("tiny_voca.server.speak_text", side_effect=UncoveredText(["Ж"])):
            with self.assertRaises(HTTPException) as caught:
                create_speech(SpeechRequest(input="你好 Ж"))
        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("cannot be pronounced", caught.exception.detail)

        with patch("tiny_voca.server.get_model", return_value=FakeModel()), \
                patch("tiny_voca.server.speak_text", side_effect=NothingToPronounce("empty")):
            with self.assertRaises(HTTPException) as caught:
                create_speech(SpeechRequest(input="。"))
        self.assertEqual(caught.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
