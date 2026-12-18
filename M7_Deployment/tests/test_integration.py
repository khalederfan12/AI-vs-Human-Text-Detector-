import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison import read_comparison
from inference import ROOT, Detector, IntegrationError, ai_probability, load_manifest, readiness, recurrent_ids


def split_words(text):
    return text.split()


def build_test_model():
    import torch
    # Test-only architecture; never registered in the application.
    return torch.nn.Sequential(torch.nn.Embedding(3, 1), torch.nn.Flatten(), torch.nn.Linear(3, 1))


class TestIntegration(unittest.TestCase):
    def test_manifest_has_all_eight_slots(self):
        models = load_manifest()
        self.assertEqual(len(models), 8)
        self.assertEqual(len({(m['architecture'], m['variant']) for m in models}), 8)
        self.assertTrue(all(m['enabled'] for m in models))

    def test_sigmoid_and_existing_probability(self):
        self.assertEqual(ai_probability(0, 'logit'), 0.5)
        self.assertAlmostEqual(ai_probability(2, 'logit'), 0.880797, places=6)
        self.assertEqual(ai_probability(0.9, 'probability'), 0.9)
        self.assertEqual(ai_probability(-1000, 'logit'), 0)
        with self.assertRaises(IntegrationError): ai_probability(float('nan'), 'logit')
        with self.assertRaises(IntegrationError): ai_probability(2, 'probability')

    def test_recurrent_padding_unknown_truncation(self):
        cfg = dict(pad_token='<pad>', unk_token='<unk>', max_length=3, padding_side='right', truncation_side='right', pad_to_max_length=True)
        vocab = {'<pad>': 0, '<unk>': 1, 'hello': 2}
        self.assertEqual(recurrent_ids(['hello', 'unknown'], vocab, cfg), ([2, 1, 0], [1, 1, 0], 2))
        cfg.update(padding_side='left', truncation_side='left')
        self.assertEqual(recurrent_ids(['hello'], vocab, cfg), ([0, 0, 2], [0, 0, 1], 1))
        self.assertEqual(recurrent_ids(['hello', 'a', 'b', 'hello'], vocab, cfg), ([1, 1, 2], [1, 1, 1], 3))
        with self.assertRaises(IntegrationError): recurrent_ids([], vocab, cfg)

    def test_comparison_empty_and_valid_csv(self):
        self.assertEqual(len(read_comparison(ROOT / 'comparison.csv')), 8)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'comparison.csv'
            p.write_text('model,variant,threshold,accuracy,precision,recall,specificity,f1,inference_ms\nRNN,raw,0.5,0.8,0.8,0.8,0.8,0.8,3\n')
            self.assertEqual(read_comparison(p)[0]['accuracy'], 0.8)
            p.write_text(p.read_text() + 'RNN,raw,0.5,0.8,0.8,0.8,0.8,0.8,3\n')
            with self.assertRaises(ValueError): read_comparison(p)

    def test_disabled_model_refuses_inference(self):
        cfg = dict(load_manifest()[0], enabled=False)
        with self.assertRaises(IntegrationError): Detector(cfg)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed')
    def test_torchscript_real_load_and_prediction_path(self):
        import torch
        class TinyTestOnlyModel(torch.nn.Module):
            def forward(self, ids):
                return ids.float().sum(dim=1) * 0 + 2.0
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            torch.jit.trace(TinyTestOnlyModel(), torch.zeros((1, 3), dtype=torch.long)).save(str(p / 'tiny.pt'))
            (p/'vocab.json').write_text(json.dumps({'<pad>':0,'<unk>':1,'hello':2}))
            config = dict(_base=d, id='toy_test_only', enabled=True, architecture='RNN', variant='raw', checkpoint='tiny.pt', format='torchscript', vocabulary='vocab.json', tokenizer_callable='test_integration:split_words', pad_token='<pad>', unk_token='<unk>', padding_side='right', truncation_side='right', pad_to_max_length=True, max_length=3, threshold=0.5, output_kind='logit', input_style='ids')
            model = Detector(config)
            result = model.predict('hello world')
            self.assertEqual(result.predicted_class, 1)
            self.assertAlmostEqual(result.ai_probability, 0.880797, places=6)
            self.assertGreaterEqual(result.inference_ms, 0)
            with self.assertRaises(ValueError): model.predict('   ')

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed')
    def test_strict_state_dict_checkpoint(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            net = build_test_model()
            with torch.no_grad():
                net[2].weight.zero_()
                net[2].bias.fill_(-2)
            torch.save({'model_state_dict': net.state_dict()}, p/'tiny.pt')
            (p/'vocab.json').write_text(json.dumps({'<pad>':0,'<unk>':1,'hello':2}))
            cfg = dict(_base=d, id='state_test_only', enabled=True, architecture='RNN', variant='raw', checkpoint='tiny.pt', format='state_dict', factory='test_integration:build_test_model', factory_kwargs={}, state_dict_key='model_state_dict', vocabulary='vocab.json', tokenizer_callable='test_integration:split_words', pad_token='<pad>', unk_token='<unk>', padding_side='right', truncation_side='right', pad_to_max_length=True, max_length=3, threshold=0.5, output_kind='logit', input_style='ids')
            result = Detector(cfg).predict('hello')
            self.assertEqual(result.predicted_class, 0)
            self.assertAlmostEqual(result.ai_probability, 0.119203, places=6)


if __name__ == '__main__':
    unittest.main()
