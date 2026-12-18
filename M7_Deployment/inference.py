"""Manifest-driven inference for the team's actual trained binary classifiers."""
from __future__ import annotations

import importlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "models.json"
ARCHITECTURES = {"RNN", "LSTM", "BERT", "RoBERTa"}
VARIANTS = {"raw", "preprocessed"}


class IntegrationError(RuntimeError):
    """Missing or incompatible artifacts; not a model prediction."""


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema_version") != 1 or not isinstance(data.get("models"), list):
        raise IntegrationError("Expected schema_version=1 and a models list.")
    ids = set()
    for model in data["models"]:
        if model.get("id") in ids or not model.get("id"):
            raise IntegrationError("Every model must have a unique non-empty id.")
        ids.add(model["id"])
        if model.get("architecture") not in ARCHITECTURES or model.get("variant") not in VARIANTS:
            raise IntegrationError(f"Invalid architecture or variant for {model['id']}.")
        model["_base"] = str(path.parent)
    return data["models"]


def artifact_path(config: dict, key: str) -> Path:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IntegrationError(f"Missing manifest field: {key}")
    return (Path(config["_base"]) / value).resolve()


def readiness(config: dict) -> list[str]:
    """List expected artifacts/metadata that are not yet supplied (no model load)."""
    if not config.get("enabled", False):
        return ["Not enabled: awaiting teammate handoff and verified configuration."]
    issues = []
    def require(key: str):
        if config.get(key) is None or config.get(key) == "":
            issues.append(f"Missing {key}")
    def check_file(key: str, directory: bool = False):
        try:
            p = artifact_path(config, key)
            if not (p.is_dir() if directory else p.is_file()):
                issues.append(f"Missing {key}: {p.name}")
        except IntegrationError as e:
            issues.append(str(e))
    check_file("checkpoint")
    if config.get("format") in {"m4_bert_delta", "m5_roberta_delta"}:
        check_file("tokenizer_path", directory=True)
        check_file("base_encoder", directory=True)
        if config.get("base_encoder"):
            base = artifact_path(config, "base_encoder")
            for name in ("config.json", "model.safetensors"):
                if not (base / name).is_file(): issues.append(f"Missing base encoder {name}")
        return issues
    if config.get("format") in {"m2_rnn", "m3_lstm"}:
        if config["format"] == "m2_rnn":
            check_file("vocabulary")
            if config["architecture"] != "RNN":
                issues.append("m2_rnn requires the RNN architecture")
        elif config["architecture"] != "LSTM":
            issues.append("m3_lstm requires the LSTM architecture")
        return issues
    if config.get("format") == "state_dict":
        require("factory")
    elif config.get("format") != "torchscript":
        issues.append("format must be state_dict or torchscript")
    if config["variant"] == "preprocessed":
        require("preprocessor")
    if config["architecture"] in {"RNN", "LSTM"}:
        check_file("vocabulary")
        for key in ("tokenizer_callable", "pad_token", "unk_token", "padding_side", "truncation_side"):
            require(key)
        if config.get("input_style") not in {"ids", "ids_lengths", "ids_mask"}:
            issues.append("Recurrent input_style must be ids, ids_lengths or ids_mask")
    else:
        check_file("tokenizer_path", directory=True)
        for key in ("padding_side", "truncation_side"):
            require(key)
        if config.get("input_style") not in {"hf_kwargs", "hf_positional"}:
            issues.append("Transformer input_style must be hf_kwargs or hf_positional")
    for key in ("output_kind", "max_length", "threshold", "input_style", "pad_to_max_length"):
        require(key)
    if config.get("output_kind") not in {"logit", "probability"}:
        issues.append("output_kind must be logit or probability")
    if type(config.get("max_length")) is not int or config["max_length"] <= 0:
        issues.append("max_length must be a positive integer")
    threshold = config.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        issues.append("threshold must be a number between 0 and 1")
    for key in ("padding_side", "truncation_side"):
        if config.get(key) not in {"left", "right"}:
            issues.append(f"{key} must be left or right")
    if type(config.get("pad_to_max_length")) is not bool:
        issues.append("pad_to_max_length must be true or false")
    return issues


def resolve_callable(reference: str):
    """Load a trusted local teammate function/class (module:attribute)."""
    module, sep, name = reference.partition(":")
    if not sep or not module or not name:
        raise IntegrationError(f"Invalid callable reference: {reference}")
    try:
        result = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as e:
        raise IntegrationError(f"Cannot import {reference}: {e}") from e
    if not callable(result):
        raise IntegrationError(f"Not callable: {reference}")
    return result


def recurrent_ids(tokens, vocab: dict, config: dict) -> tuple[list[int], list[int], int]:
    """Exactly the manifest's vocabulary, padding and truncation conventions."""
    if not isinstance(tokens, (list, tuple)) or any(not isinstance(t, str) for t in tokens):
        raise IntegrationError("Recurrent tokenizer must return a list of token strings.")
    try:
        pad, unk = vocab[config["pad_token"]], vocab[config["unk_token"]]
    except KeyError as e:
        raise IntegrationError(f"Missing special token in training vocabulary: {e}") from e
    limit = config["max_length"]
    kept = tokens[-limit:] if config["truncation_side"] == "left" else tokens[:limit]
    if not kept:
        raise IntegrationError("No tokens remain after preprocessing/tokenization.")
    ids = [vocab.get(t, unk) for t in kept]
    length = len(ids)
    mask = [1] * length
    if config["pad_to_max_length"]:
        padding = limit - length
        if config["padding_side"] == "left":
            ids, mask = [pad] * padding + ids, [0] * padding + mask
        else:
            ids, mask = ids + [pad] * padding, mask + [0] * padding
    return ids, mask, length


def ai_probability(value: float, output_kind: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise IntegrationError("Model returned a non-finite value.")
    if output_kind == "logit":
        return 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))
    if output_kind == "probability" and 0 <= value <= 1:
        return value
    raise IntegrationError("Model output must be one AI logit or one probability in [0, 1].")


@dataclass(frozen=True)
class Prediction:
    model_id: str
    predicted_class: int
    label: str
    ai_probability: float
    threshold: float
    inference_ms: float


class Detector:
    def __init__(self, config: dict, device: str = "cpu"):
        issues = readiness(config)
        if issues:
            raise IntegrationError("; ".join(issues))
        self.team = None
        if config.get("format") == "m5_roberta_delta":
            from team_models.roberta import TeamRobertaDetector
            self.config = config
            self.team = TeamRobertaDetector(config, artifact_path(config, "checkpoint"), artifact_path(config, "base_encoder"), artifact_path(config, "tokenizer_path"), device)
            return
        if config.get("format") == "m4_bert_delta":
            from team_models.bert import TeamBertDetector
            self.config = config
            self.team = TeamBertDetector(config, artifact_path(config, "checkpoint"), artifact_path(config, "base_encoder"), artifact_path(config, "tokenizer_path"), device)
            return
        if config.get("format") in {"m2_rnn", "m3_lstm"}:
            from team_models.recurrent import TeamRecurrentDetector
            self.config = config
            self.team = TeamRecurrentDetector(config, artifact_path(config, "checkpoint"),
                artifact_path(config, "vocabulary") if config["format"] == "m2_rnn" else None, device)
            return
        import torch
        self.torch, self.config, self.device = torch, config, torch.device(device)
        self.preprocess = resolve_callable(config["preprocessor"]) if config["variant"] == "preprocessed" else lambda text: text
        checkpoint = artifact_path(config, "checkpoint")
        if config["format"] == "torchscript":
            self.model = torch.jit.load(str(checkpoint), map_location=self.device)
        else:
            factory = resolve_callable(config["factory"])
            self.model = factory(**config.get("factory_kwargs", {}))
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            if config.get("state_dict_key"):
                state = state[config["state_dict_key"]]
            self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        if config["architecture"] in {"RNN", "LSTM"}:
            with artifact_path(config, "vocabulary").open(encoding="utf-8") as f:
                self.vocab = json.load(f)
            if not isinstance(self.vocab, dict) or any(type(v) is not int or v < 0 for v in self.vocab.values()):
                raise IntegrationError("Vocabulary must map tokens to non-negative integer IDs.")
            self.tokenize = resolve_callable(config["tokenizer_callable"])
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(artifact_path(config, "tokenizer_path")), local_files_only=True)
            self.tokenizer.padding_side = config["padding_side"]
            self.tokenizer.truncation_side = config["truncation_side"]

    def predict(self, text: str) -> Prediction:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter non-empty English text.")
        if self.team is not None:
            started = time.perf_counter()
            probability = ai_probability(self.team.probability(text), "probability")
            predicted = int(probability >= self.team.threshold)
            return Prediction(self.config["id"], predicted, "AI-generated" if predicted else "Human-written", probability,
                self.team.threshold, (time.perf_counter() - started) * 1000)
        cfg, torch = self.config, self.torch
        started = time.perf_counter()
        processed = self.preprocess(text)
        if not isinstance(processed, str) or not processed.strip():
            raise IntegrationError("No text remains after preprocessing.")
        with torch.inference_mode():
            if cfg["architecture"] in {"RNN", "LSTM"}:
                ids, mask, length = recurrent_ids(self.tokenize(processed), self.vocab, cfg)
                ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                if cfg["input_style"] == "ids_lengths":
                    # Lengths stay on CPU for pack_padded_sequence.
                    out = self.model(ids, torch.tensor([length], dtype=torch.long))
                elif cfg["input_style"] == "ids_mask":
                    out = self.model(ids, torch.tensor([mask], dtype=torch.long, device=self.device))
                else:
                    out = self.model(ids)
            else:
                encoded = self.tokenizer(processed, return_tensors="pt", truncation=True,
                    max_length=cfg["max_length"], padding="max_length" if cfg["pad_to_max_length"] else False,
                    return_attention_mask=True, return_token_type_ids=cfg.get("use_token_type_ids", False))
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                if cfg["input_style"] == "hf_positional":
                    args = [encoded["input_ids"], encoded["attention_mask"]]
                    if cfg.get("use_token_type_ids", False):
                        args.append(encoded["token_type_ids"])
                    out = self.model(*args)
                else:
                    out = self.model(**encoded)
            if cfg.get("output_key"):
                out = out[cfg["output_key"]] if isinstance(out, dict) else getattr(out, cfg["output_key"])
            if cfg.get("output_index") is not None:
                out = out[cfg["output_index"]]
            if not isinstance(out, torch.Tensor) or out.numel() != 1:
                raise IntegrationError("Expected exactly one scalar output for a single example. Adapt the model forward method.")
            probability = ai_probability(out.detach().cpu().item(), cfg["output_kind"])
        elapsed_ms = (time.perf_counter() - started) * 1000
        threshold = float(cfg["threshold"])
        predicted = int(probability >= threshold)
        return Prediction(cfg["id"], predicted, "AI-generated" if predicted else "Human-written", probability, threshold, elapsed_ms)


def predict_text(text: str, model_id: str, manifest: str | Path = DEFAULT_MANIFEST, device: str = "cpu") -> dict[str, Any]:
    """Load a saved model and matching text encoder, then predict one text."""
    from dataclasses import asdict
    configs = {m["id"]: m for m in load_manifest(manifest)}
    if model_id not in configs:
        raise ValueError(f"Unknown model ID: {model_id}. Available: {', '.join(configs)}")
    return asdict(Detector(configs[model_id], device=device).predict(text))
