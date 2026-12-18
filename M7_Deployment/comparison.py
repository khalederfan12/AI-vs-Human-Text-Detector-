"""Read the real evaluation artifacts delivered by M6, never synthesize scores."""
import csv
import math
from pathlib import Path

METRICS = ("accuracy", "precision", "recall", "specificity", "f1")
FIELDS = ("model", "variant", "threshold", *METRICS, "inference_ms")


def read_comparison(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
            raise ValueError("Comparison CSV requires columns: " + ", ".join(FIELDS))
        for row in reader:
            model, variant = row["model"].strip(), row["variant"].strip()
            if model not in {"RNN", "LSTM", "BERT", "RoBERTa"} or variant not in {"raw", "preprocessed"}:
                raise ValueError(f"Invalid model or variant: {model}/{variant}")
            if (model, variant) in seen:
                raise ValueError(f"Duplicate final test result: {model}/{variant}")
            seen.add((model, variant))
            values = {k: float(row[k]) for k in ("threshold", *METRICS, "inference_ms")}
            if any(not math.isfinite(v) for v in values.values()):
                raise ValueError("Metrics must be finite.")
            if any(not 0 <= values[k] <= 1 for k in ("threshold", *METRICS)) or values["inference_ms"] < 0:
                raise ValueError("Use 0–1 metric fractions, a 0–1 threshold and nonnegative milliseconds.")
            rows.append({"model": model, "variant": variant, **values})
    return rows
