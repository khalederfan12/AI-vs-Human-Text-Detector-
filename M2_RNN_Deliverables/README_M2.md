# M2 — RNN (from scratch) — hand-off


## 🚀 Start here (for teammates)

### What you need from `m2_rnn/`
| Who | Needs | Why |
|---|---|---|
| **M6** (evaluation) | `rnn_lib.py`, `outputs/best/`, `outputs/results/`, `outputs/figures/` | Load the best checkpoints, evaluate on the **test set**, build curves / comparison tables |
| **M7** (app + report) | `rnn_lib.py`, `outputs/best/`, `outputs/figures/` | Load the model in the Streamlit app, figures for the report |


> ⚠️ **Large file on Google Drive:**("Preprocessed checkpoint file") `rnn_preprocessed_best.pt` (34 MB) is too large for the GitHub web upload.
> Download it from: https://drive.google.com/file/d/1OszwerjkUCol4aJUz_ei7s3lduo4Ug47/view?usp=sharing
> and place it in `outputs/best/` (next to `rnn_preprocessed_best.pt`'s vocab `rnn_vocab_preprocessed.json`).
>
> 
## Contents
| Path | What |
|---|---|
| `rnn_training.ipynb` | Full notebook (executed): architecture, data inspection, experiments, curves, selection, inference demo |
| `rnn_lib.py` | Model (manual RNN cell), training loop, `load_checkpoint()`, `predict_text()` — **needed by M6/M7** |
| `run_all.py` | CLI runner for the same grid (`python run_all.py <raw|preprocessed> <M1_data_dir> <out_dir>`), resumable |
| `outputs/results/rnn_results.csv` | One row per run (config, best epoch, best val acc/loss, train time, #params, checkpoint path) |
| `outputs/results/rnn_history.csv` | Per-epoch train/val loss + accuracy for every run (for M6 curves) |
| `outputs/results/rnn_best_configs.csv` | Selected best run per input variant (validation only) |
| `outputs/figures/` | Curves per run, best val-acc vs LR / dropout / hidden size |
| `outputs/best/` | **Best checkpoints + matching vocab** (`rnn_raw_best.pt`, `rnn_preprocessed_best.pt`, `rnn_vocab_*.json`) |
| `outputs/checkpoints/<run>/epoch_XX.pt, best.pt` | Per-epoch checkpoints (git-ignored, ~3 GB; regenerate with `run_all.py` or get them from the shared link: <ADD LINK>) |

## Result (validation only; test untouched)
* Raw: `rnn_raw_lr0.001_dp0.3_h128`, epoch 8, val acc **0.9476**
* Preprocessed: `rnn_preprocessed_lr0.003_dp0.3_h128`, epoch 7, val acc **0.9161**

## For M6 / M7
```python
import rnn_lib as L
b = L.load_checkpoint("outputs/best/rnn_raw_best.pt", "outputs/best/rnn_vocab_raw.json")
L.predict_text("some text", b)   # {'label': 0/1, 'label_name': ..., 'ai_probability': p}
```
* Threshold 0.5 on P(AI); AI = positive class. `bundle["variant"]` tells which preprocessing the checkpoint expects (preprocessed checkpoints apply the M1 NLTK preprocessing internally -> needs `nltk` data: stopwords, wordnet, omw-1.4).
* Batch evaluation: `L.evaluate(model, SeqDataset, return_preds=True)` returns probabilities; use `L.encode(text, vocab, variant, max_len)`.
* Raw vocabulary was built by M2 from `train_raw.csv` only (min_freq 2, 30k cap, case + punctuation kept); preprocessed uses M1's `vocab.json`.
* Dependencies: torch, pandas, numpy, matplotlib, nltk (inference of preprocessed variant).

## Run
```bash
pip install -r requirements.txt
export M1_DATA_DIR=<folder with M1 csv files + vocab.json>
jupyter notebook rnn_training.ipynb      # or: python run_all.py raw $M1_DATA_DIR outputs ; python run_all.py preprocessed $M1_DATA_DIR outputs
```
Training is resumable (finished runs are skipped). Full grid: 16 runs, ~1.5-2 h on 4 CPU cores. Inference of the preprocessed variant needs `nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')`.
