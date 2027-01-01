import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_voca.config import Config
from tiny_voca.model import SourceFilter


class HarmonicEqTests(unittest.TestCase):
    def test_curve_is_low_mid_shelf(self):
        config = Config()
        vocoder = SourceFilter(config)
        frequencies = torch.fft.rfftfreq(config.synth_fft, 1 / config.sample_rate)
        curve = vocoder.harmonic_eq
        self.assertEqual(tuple(curve.shape), (config.synth_fft // 2 + 1,))
        self.assertAlmostEqual(float(curve[frequencies <= 200].max()), 1.0, places=6)
        high = float(curve[frequencies >= 2600].min())
        self.assertAlmostEqual(20 * math.log10(high), -12.0, places=4)
        at_1k = float(curve[(frequencies - 1000).abs().argmin()])
        self.assertGreater(at_1k, high)
        self.assertLess(at_1k, 1.0)

    def test_forward_applies_curve_when_enabled(self):
        torch.manual_seed(0)
        config = Config()
        vocoder = SourceFilter(config).eval()
        frames = 4
        hidden = torch.zeros(1, frames, config.channels)
        f0 = torch.full((1, frames), 200.0)
        lengths = torch.tensor([frames])
        noise = torch.zeros(1, frames * config.hop)
        with torch.inference_mode():
            plain = vocoder(hidden, f0, lengths, noise=noise)
            equalized = vocoder(hidden, f0, lengths, noise=noise, harmonic_eq=vocoder.harmonic_eq)
        self.assertEqual(plain.shape, equalized.shape)
        self.assertGreater(float(plain.square().mean()), float(equalized.square().mean()))
        self.assertGreater(float(equalized.square().mean()), 0.0)


if __name__ == "__main__":
    unittest.main()
