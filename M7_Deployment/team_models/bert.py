"""M4 inference: exact saved base encoder plus validated fine-tuning delta."""
import torch
from transformers import AutoTokenizer
from .bert_model import restore_checkpoint
from .recurrent import preprocess_m1


class TeamBertDetector:
    def __init__(self, config, checkpoint, base_encoder, tokenizer_path, device='cpu'):
        self.device = torch.device(device)
        self.model, ckpt = restore_checkpoint(checkpoint, base_encoder, self.device)
        self.cfg = ckpt['config']
        self.threshold = float(ckpt['threshold'])
        if ckpt['base_model'] != 'bert-base-uncased' or self.cfg['variant'] != config['variant']:
            raise ValueError('BERT checkpoint variant/base encoder mismatch')
        if self.cfg['max_length'] != config['max_length'] or self.threshold != config['threshold'] or self.cfg['run_id'] != config['run_id']:
            raise ValueError('BERT checkpoint configuration differs from selected run')
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)

    @torch.inference_mode()
    def probability(self, text):
        if self.cfg['variant'] == 'preprocessed':
            text = preprocess_m1(text)
            if not text.strip():
                raise ValueError('No tokens remain after M1 preprocessing.')
        batch = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=self.cfg['max_length'], padding='max_length')
        return self.model(batch['input_ids'].to(self.device), batch['attention_mask'].to(self.device)).sigmoid().item()
