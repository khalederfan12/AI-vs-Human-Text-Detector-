"""These smoke tests use the team's real checkpoints when staged locally."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Detector, load_manifest, readiness


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class TestTeamCheckpoints(unittest.TestCase):
    def test_each_staged_checkpoint(self):
        for config in load_manifest():
            if config["architecture"] not in ("RNN", "LSTM"):
                continue
            with self.subTest(model=config["id"]):
                if readiness(config):
                    self.skipTest("Stage the actual M2/M3 checkpoints first")
                model = Detector(config)
                for text in ("I went to the store yesterday because I needed milk.", "The following analysis provides an overview of key considerations and practical implications."):
                    result = model.predict(text)
                    self.assertTrue(math.isfinite(result.ai_probability))
                    self.assertTrue(0 <= result.ai_probability <= 1)
                    self.assertEqual(result.predicted_class, int(result.ai_probability >= 0.5))
                    self.assertEqual(result.threshold, 0.5)
                if config["variant"] == "raw":
                    tokens = model.team.encode("Hello, WORLD! 42")
                    self.assertTrue(tokens)

    def test_raw_tokenizers_are_different(self):
        from team_models.recurrent import tokenize_lstm_raw, rnn_lib
        self.assertEqual(rnn_lib.tokenize("Hello, WORLD! 42", "raw"), ["Hello", ",", "WORLD", "!", "42"])
        self.assertEqual(tokenize_lstm_raw("Hello, WORLD! 42"), ["hello", "world", "42"])


if __name__ == "__main__":
    unittest.main()
