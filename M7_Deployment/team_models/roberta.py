"""M5 RoBERTa: original saved encoder and compact validation-selected head/layer weights."""
import torch
from torch import nn
from transformers import AutoModel, RobertaTokenizerFast
from .recurrent import preprocess_m1


class RequiredRoBERTaHead(nn.Module):
    def __init__(self, in_features=768, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, 512), nn.ReLU(), nn.Dropout(dropout), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256,128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128,64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class RoBERTaClassifier(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, input_ids, attention_mask):
        return self.head(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:,0,:])


class TeamRobertaDetector:
    def __init__(self, config, checkpoint, base_encoder, tokenizer_path, device='cpu'):
        self.device = torch.device(device)
        ckpt = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
        cfg = ckpt['config']
        if cfg['model'] != 'RoBERTa' or cfg['variant'] != config['variant'] or cfg['run_id'] != config['run_id'] or cfg['max_length'] != config['max_length'] or cfg['head'] != 'required' or cfg['unfreeze_layers'] != 2 or ckpt['epoch'] != config['epoch']:
            raise ValueError('RoBERTa checkpoint does not match selected M5 run')
        encoder, info = AutoModel.from_pretrained(str(base_encoder), local_files_only=True, output_loading_info=True)
        if info['missing_keys'] or info['unexpected_keys'] or info['mismatched_keys']:
            raise ValueError(f'RoBERTa base encoder mismatch: {info}')
        self.model = RoBERTaClassifier(encoder, RequiredRoBERTaHead(dropout=cfg['dropout']))
        self.model.encoder.requires_grad_(False)
        for layer in encoder.encoder.layer[-cfg['unfreeze_layers']:]:
            layer.requires_grad_(True)
        expected = {n for n,p in self.model.named_parameters() if p.requires_grad}
        state = ckpt['model_state_dict']
        if set(state) != expected:
            raise ValueError('RoBERTa fine-tuning delta missing or contains unexpected weights')
        incompatible = self.model.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys or set(incompatible.missing_keys) != set(self.model.state_dict()) - expected:
            raise ValueError('RoBERTa delta does not match the original base')
        self.model.to(self.device).eval()
        self.cfg = cfg
        self.threshold = float(config['threshold'])
        self.tokenizer = RobertaTokenizerFast.from_pretrained(str(tokenizer_path), local_files_only=True)
        if len(self.tokenizer) != encoder.config.vocab_size or self.tokenizer.cls_token_id != 0:
            raise ValueError('RoBERTa tokenizer does not match original encoder')

    @torch.inference_mode()
    def probability(self, text):
        if self.cfg['variant'] == 'preprocessed':
            text = preprocess_m1(text)
            if not text.strip(): raise ValueError('No tokens remain after M1 preprocessing.')
        batch = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=self.cfg['max_length'], padding='max_length')
        return self.model(batch['input_ids'].to(self.device), batch['attention_mask'].to(self.device)).sigmoid().item()
