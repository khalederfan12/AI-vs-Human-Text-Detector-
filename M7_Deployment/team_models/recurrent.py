"""Inference adapters matching the actual M1–M3 handoffs (no retraining)."""
from __future__ import annotations

import json
import re
import string
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn
from . import rnn_lib


@lru_cache(maxsize=1)
def _nltk_resources():
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    try:
        words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("dogs")
    except LookupError as exc:
        raise RuntimeError("Install M1 NLTK resources: python -m nltk.downloader stopwords wordnet omw-1.4") from exc
    return words, lemmatizer


def preprocess_m1(text: str) -> str:
    """Exact cell 7b0fe014 in M1_HC3_Data_Preprocessing_FIXED.ipynb."""
    stopwords, lemmatizer = _nltk_resources()
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    tokens = re.findall(r"[a-z]+", text)
    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t not in stopwords)


def tokenize_lstm_raw(text: str) -> list[str]:
    # M3 uses lowercase words/digits; M2 retains case and punctuation.
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", str(text).lower())


class ScratchLSTMLayer(nn.Module):
    # Exact recurrent implementation from M3_Colab.ipynb, cell 8 / model cell.
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_linear = nn.Linear(input_size, 4 * hidden_size)
        self.hidden_linear = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

    def forward(self, x, lengths):
        batch_size, seq_len, _ = x.shape
        h = x.new_zeros(batch_size, self.hidden_size)
        c = x.new_zeros(batch_size, self.hidden_size)
        outputs = []
        for t in range(seq_len):
            gates = self.input_linear(x[:, t, :]) + self.hidden_linear(h)
            i, f, g, o = gates.chunk(4, dim=1)
            i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
            c_new = f * c + i * g
            h_new = o * torch.tanh(c_new)
            active = (lengths > t).unsqueeze(1)
            h, c = torch.where(active, h_new, h), torch.where(active, c_new, c)
            outputs.append(h)
        return torch.stack(outputs, dim=1), h


class ScratchLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_size=128, num_layers=1, dropout=0.3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.input_dropout = nn.Dropout(dropout)
        self.lstm_layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            self.lstm_layers.append(ScratchLSTMLayer(embedding_dim if layer_idx == 0 else hidden_size, hidden_size))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_size // 2, 1))

    def forward(self, input_ids, lengths):
        x = self.input_dropout(self.embedding(input_ids))
        final_state = None
        for layer in self.lstm_layers:
            x, final_state = layer(x, lengths)
        return self.classifier(self.dropout(final_state)).squeeze(1)


class TeamRecurrentDetector:
    def __init__(self, config, checkpoint: Path, vocabulary: Path | None, device="cpu"):
        self.variant = config["variant"]
        self.device = torch.device(device)
        self.kind = config["format"]
        # Files contain tensors/primitive metadata only. No arbitrary pickle loading.
        ck = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        if self.kind == "m2_rnn":
            if ck["run_cfg"]["variant"] != self.variant:
                raise ValueError("RNN checkpoint and input variant do not match.")
            self.model = rnn_lib.RNNClassifier(**ck["model_cfg"])
            self.model.load_state_dict(ck["model_state"], strict=True)
            self.max_len = int(ck["run_cfg"]["max_len"])
            self.threshold = float(ck.get("threshold", 0.5))
            self.vocab = json.loads(vocabulary.read_text(encoding="utf-8"))
            expected_size = int(ck["model_cfg"]["vocab_size"])
        elif self.kind == "m3_lstm":
            if ck["version"] != self.variant:
                raise ValueError("LSTM checkpoint and input variant do not match.")
            params = ck["config"]
            expected_size = int(ck["vocab_size"])
            self.model = ScratchLSTMClassifier(expected_size, params["embedding_dim"], params["hidden_size"], params["num_layers"], params["dropout"])
            self.model.load_state_dict(ck["model_state_dict"], strict=True)
            self.vocab = ck["vocab"]
            self.max_len = int(ck["max_len"])
            self.threshold = 0.5  # Training notebook explicitly uses >= 0.5.
        else:
            raise ValueError(f"Unsupported teammate checkpoint format {self.kind}")
        if self.vocab.get("<PAD>") != 0 or self.vocab.get("<UNK>") != 1:
            raise ValueError("Vocabulary pad/unknown IDs do not match training.")
        if len(self.vocab) != expected_size or set(self.vocab.values()) != set(range(expected_size)):
            raise ValueError("Vocabulary IDs don't match the model's embedding size.")
        if self.max_len <= 0 or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid checkpoint sequence length or threshold.")
        if config.get("expected_max_length") != self.max_len or config.get("threshold") != self.threshold:
            raise ValueError("Checkpoint sequence length/threshold differs from the verified handoff manifest.")
        self.model.to(self.device).eval()

    def encode(self, text):
        prepared = preprocess_m1(text) if self.variant == "preprocessed" else text
        if self.kind == "m2_rnn":
            return rnn_lib.encode(prepared, self.vocab, self.variant, self.max_len)
        tokens = prepared.split() if self.variant == "preprocessed" else tokenize_lstm_raw(prepared)
        return [self.vocab.get(token, 1) for token in tokens[:self.max_len]] or [1]

    @torch.inference_mode()
    def probability(self, text):
        ids = self.encode(text)
        x, lengths = rnn_lib.collate([ids], self.device)
        logits = self.model(x, lengths)
        if logits.numel() != 1:
            raise ValueError("Expected one binary logit.")
        return torch.sigmoid(logits).item()
