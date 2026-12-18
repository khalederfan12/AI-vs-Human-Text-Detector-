"""Stage the actual M2/M3 checkpoints, vocabulary and reported results without duplicating model weights in Git."""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import urllib.request
import zipfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
RNN_DRIVE = "https://drive.usercontent.google.com/download?id=1OszwerjkUCol4aJUz_ei7s3lduo4Ug47&export=download&confirm=t"


def copy_zip_member(z, name, dest):
    # Match only a named file; never extract arbitrary archive paths.
    matches = [n for n in z.namelist() if PurePosixPath(n).name == name and not n.endswith("/")]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name} in the M3 archive, found {len(matches)}")
    with z.open(matches[0]) as src:
        if dest is None:
            return src.read()
        with dest.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def download_rnn(path):
    partial = path.with_suffix(".download")
    print("Downloading M2 preprocessed checkpoint from the team README Drive link...")
    try:
        with urllib.request.urlopen(RNN_DRIVE, timeout=120) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if not zipfile.is_zipfile(partial):
            raise ValueError("Drive returned something other than the PyTorch ZIP checkpoint. Download manually from README_M2.md.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT.parent)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--m3-zip", type=Path, help="Path to the M3 m3_lstm_output.zip handoff")
    group.add_argument("--m3-dir", type=Path, help="Path to the extracted directory containing lstm_results.csv and checkpoints")
    parser.add_argument("--download-rnn", action="store_true", help="Download the missing preprocessed RNN checkpoint from team Drive")
    args = parser.parse_args()
    best = args.repo_root / "M2_RNN_Deliverables" / "outputs" / "best"
    results = best.parent / "results"
    artifacts = ROOT / "artifacts"
    figures = ROOT / "figures"
    artifacts.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    pending = best / "rnn_preprocessed_best.pt"
    for name in ("rnn_raw_best.pt", "rnn_preprocessed_best.pt", "rnn_vocab_raw.json", "rnn_vocab_preprocessed.json"):
        source, dest = best / name, artifacts / name
        if name == pending.name and not source.is_file():
            if dest.is_file() and zipfile.is_zipfile(dest):
                print("Reusing staged preprocessed RNN checkpoint.")
            elif args.download_rnn:
                # Keep downloaded large weights in the ignored M7 artifacts directory.
                download_rnn(dest)
            else:
                raise FileNotFoundError("Missing preprocessed RNN checkpoint; pass --download-rnn or supply it from the team Drive.")
        else:
            shutil.copy2(source, dest)
    for path in (best.parent / "figures").glob("*.png"):
        shutil.copy2(path, figures / path.name)

    validation_rows = []
    with (results / "rnn_best_configs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            validation_rows.append(["RNN", row["variant"], "accuracy", row["best_val_acc"], row["best_epoch"], row["run_id"]])

    with (zipfile.ZipFile(args.m3_zip) if args.m3_zip else nullcontext(None)) as z:
        def m3_file(name, dest=None):
            if z is not None:
                return copy_zip_member(z, name, dest)
            source = args.m3_dir / name
            if dest is None:
                return source.read_bytes()
            shutil.copy2(source, dest)
        records = list(csv.DictReader(m3_file("lstm_results.csv").decode("utf-8-sig").splitlines()))
        provisional = []
        for variant in ("raw", "preprocessed"):
            # Select on validation F1 only, NOT on test accuracy/F1.
            selected = max((r for r in records if r["version"] == variant), key=lambda r: float(r["best_validation_f1"]))
            name = f"lstm_{variant}_{selected['experiment']}_best.pt"
            m3_file(name, artifacts / f"lstm_{variant}_best.pt")
            validation_rows.append(["LSTM", variant, "F1", selected["best_validation_f1"], selected["best_epoch"], selected["experiment"]])
            tn, fp = int(selected["tn"]), int(selected["fp"])
            provisional.append(["LSTM", variant, 0.5, selected["test_accuracy"], selected["test_precision"], selected["test_recall"], tn/(tn+fp), selected["test_f1"], float(selected["test_inference_seconds_per_sample"])*1000])
        # M3's per-variant history/figure filenames were overwritten by later experiments.
        # Do not relabel them as the validation-selected baselines.

    with (ROOT / "validation_selection.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "variant", "selection_metric", "validation_score", "selected_epoch", "experiment"])
        writer.writerows(validation_rows)
    with (ROOT / "team_reported_test.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "variant", "threshold", "accuracy", "precision", "recall", "specificity", "f1", "inference_ms"])
        writer.writerows(provisional)

    with (ROOT / "artifact_hashes.txt").open("w", encoding="utf-8") as f:
        for path in sorted(artifacts.glob("*")):
            if path.suffix in {".pt", ".json"}:
                with path.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                print(f"{digest}  {path.name}", file=f)
    print("M2/M3 artifacts staged. Run python check_models.py --smoke; final M6 metrics remain separate.")


if __name__ == "__main__":
    main()
