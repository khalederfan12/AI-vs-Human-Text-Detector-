"""BERT CLS classifier and portable delta checkpoints (PyTorch)."""
from pathlib import Path
import torch
from torch import nn

MODEL_NAME = 'bert-base-uncased'
HEADS = {'required': [768, 512, 256, 128, 64, 1], 'alternative': [768, 128, 1]}

class BertClassifier(nn.Module):
    def __init__(self, encoder, head='required', dropout=0.2):
        super().__init__()
        self.encoder = encoder
        if encoder.config.hidden_size != 768:
            raise ValueError('Expected BERT base (768 hidden dimensions)')
        self.head_name, self.dropout = head, dropout
        dims = HEADS[head]
        layers = []
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.extend([nn.ReLU(), nn.Dropout(dropout)])
        self.head = nn.Sequential(*layers)
        self.configure_encoder(0)

    def configure_encoder(self, n):
        self.n_unfrozen = n
        self.encoder.requires_grad_(False)
        if n:
            for layer in self.encoder.encoder.layer[-n:]:
                layer.requires_grad_(True)
        self.head.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # frozen layers keep dropout disabled
        if mode and self.n_unfrozen:
            for layer in self.encoder.encoder.layer[-self.n_unfrozen:]:
                layer.train()
        return self

    def cls(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]

    def forward(self, input_ids, attention_mask):
        return self.head(self.cls(input_ids, attention_mask)).squeeze(-1)


def load_base(path):
    from transformers import AutoModel
    return AutoModel.from_pretrained(str(path), add_pooling_layer=False, local_files_only=True)


def save_checkpoint(path, model, config, epoch, metrics):
    # Frozen parameters are stored exactly once in base_encoder/. The checkpoint
    # stores the head and any fine-tuned encoder parameters, not random weights.
    delta = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    payload = {'format_version': 1, 'config': dict(config), 'epoch': epoch,
               'metrics': dict(metrics), 'model_state': delta, 'base_model': MODEL_NAME,
               'threshold': 0.5, 'base_encoder_dir': 'base_encoder', 'tokenizer_dir': 'tokenizer'}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(payload, tmp); tmp.replace(path)


def restore_checkpoint(path, base_dir, device='cpu', encoder=None):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    model = BertClassifier(encoder if encoder is not None else load_base(base_dir), cfg['head'], cfg['dropout'])
    model.configure_encoder(cfg['unfreeze_layers'])
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if set(ckpt['model_state']) != expected:
        raise ValueError('Incomplete or incompatible checkpoint')
    incompatible = model.load_state_dict(ckpt['model_state'], strict=False)
    if incompatible.unexpected_keys or set(incompatible.missing_keys) != set(model.state_dict()) - expected:
        raise ValueError('Checkpoint delta keys do not match the frozen base model')
    return model.to(device).eval(), ckpt
