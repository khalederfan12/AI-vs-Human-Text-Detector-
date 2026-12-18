# AI vs Human Text Detector - M7 integration

**Alexandria National University | Deep Learning Final Project | 19 December 2026**

This is the M7 deployment package integrated against the team's GitHub revision `fb49cb056729eaa6abd964ae69a6a4220f674f03`, M1's attached notebook, M2's checkpoint handoff and M3's attached notebook/output ZIP. RNN and LSTM raw/preprocessed variants have exact checkpoint adapters; their actual model files are staged locally with `setup_artifacts.py`. BERT is integrated through the M4 saved base encoder and validation-selected fine-tuning delta; RoBERTa is integrated using M5's original saved encoder, tokenizer and validated fine-tuning delta. No dummy scores or model predictions are shown. `comparison.csv` contains all eight test-result rows, with both LSTM rows recomputed from the actual deployed checkpoints.

## Quick start with the team's repository

Place the whole `M7_Deployment` folder at the root of `AI-vs-Human-Text-Detector-` (beside `M2_RNN_Deliverables`). Install the dependencies, then from `M7_Deployment` run:

```powershell
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4
python setup_artifacts.py --m3-zip "C:\path\to\m3_lstm_output.zip" --download-rnn
python setup_bert.py --m4-dir "D:\Uni\semester 7\Deep Learning\Final_Project\outputs"
python setup_roberta.py --m5-dir "D:\Uni\semester 7\Deep Learning\Final_Project\roberta_outputs (1)"
python check_models.py --smoke
python start_app.py
```

If M3's files are already extracted, use `python setup_artifacts.py --m3-dir "D:\Uni\semester 7\Deep Learning\Final_Project\m3_lstm_output\m3_lstm_output" --download-rnn` instead of the ZIP command.

The staging script copies the raw RNN checkpoint and both matching JSON vocabularies from M2 in GitHub, downloads the missing preprocessed RNN checkpoint from the Drive link in `README_M2.md` when requested, selects each LSTM checkpoint using **validation F1 only**, and extracts the chosen checkpoint from M3's ZIP. Model weights are Git-ignored rather than duplicated in the repository. No test rows are used to select a model. The M3 checkpoints embed their exact vocabulary and model configuration; M2 uses its original `rnn_lib.py` and matching external vocabulary. See `INTEGRATION_STATUS.md` for results and caveats.

## Run locally (Python 3.11 or 3.12)

Open PowerShell or a terminal in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python start_app.py
```

On macOS/Linux use `source .venv/bin/activate`. CPU is the default for the app. Use a team-approved CUDA PyTorch installation if you need GPU inference. Open the local URL shown by Streamlit. Run tests with `python -m unittest discover -s tests -v`.

M4 and M5 staging copy only the selected BERT and RoBERTa checkpoints, saved tokenizer and frozen base encoder into the git-ignored artifacts directory. Both selected runs use max length 128, required head, dropout 0.2 and final two fine-tuned encoder layers.


## Final evaluation (M6 + M7 correction)

The comparison page reads comparison.csv (eight real test results). Six rows come from M6 and the two LSTM rows are actual CPU checkpoint reruns. All scores are fractions, threshold 0.5, with AI as class 1. See evaluation/README.md for provenance, correction, and limitations. Original M6 files on disk were not modified.

To reproduce the LSTM evaluation and regenerate the comparison tables and figures:

```powershell
python evaluate_selected_lstm.py --data-dir "C:\path\to\M1\data" --output-dir "C:\path\to\lstm_predictions"
python setup_evaluation.py --m6-dir "C:\path\to\M6_for_M7" --predictions-dir "C:\path\to\lstm_predictions"
```

Use the original fixed raw and preprocessed test CSVs. No training or checkpoint selection is performed during evaluation. Do not use the original M6 LSTM prediction files for the baseline. The team maintains the technical report separately; it is intentionally excluded from this deployment branch.

## Verification

All eight actual trained checkpoints passed CPU inference smoke tests; see INTEGRATION_STATUS.md. This is not a guarantee of authorship detection outside HC3. The application is local; large checkpoint weights/base encoders are not in the ZIP or Git. Provide accessible artifact links to teammates. Do not add artifacts/ to Git.
