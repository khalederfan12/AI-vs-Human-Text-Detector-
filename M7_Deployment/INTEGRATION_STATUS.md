# M7 integration handoff - 17 December 2026

Latest: all 8 models integrated, M6 comparison populated with corrected LSTM results. Sections below describe earlier integration stages.

## Inputs actually reviewed

- GitHub `khalederfan12/AI-vs-Human-Text-Detector-`, commit `fb49cb056729eaa6abd964ae69a6a4220f674f03` (M2 deliverables).
- M1 attached `M1_HC3_Data_Preprocessing_FIXED.ipynb`; M3 attached `M3_Colab.ipynb` and `m3_lstm_output.zip`.
- M2 preprocessed checkpoint Drive link in `README_M2.md`: file ID `1OszwerjkUCol4aJUz_ei7s3lduo4Ug47`. Actual 33,882,267-byte PyTorch archive downloaded successfully for staging.

## Integrated architecture variants

| Model/input | Selection metric | Score | Epoch | Model artifact |
|---|---|---:|---:|---|
| RNN raw | Validation accuracy | 0.947597 | 8 | rnn_raw_best.pt |
| RNN preprocessed | Validation accuracy | 0.916114 | 7 | rnn_preprocessed_best.pt |
| LSTM raw | Validation F1 | 0.938116 | 5 | lstm_raw_baseline_best.pt |
| LSTM preprocessed | Validation F1 | 0.943148 | 11 | lstm_preprocessed_baseline_best.pt |

The validation metrics differ and should not be treated as a single ranking. The LSTM baseline is best by validation F1 for both variants; the M3 archive contains experiment-named checkpoints rather than the generic `lstm_raw_best.pt` and `lstm_preprocessed_best.pt` referenced in its notebook. The staging script maps the correct files.

## Important technical differences

- The RNN raw tokenizer preserves case and punctuation; the LSTM raw tokenizer lowercases and removes punctuation except apostrophes inside words. Their raw vocabularies are distinct and must never be interchanged.
- Both preprocessed variants use M1's exact lowercase, ASCII punctuation removal, alphabetic token filtering, English stopword removal and WordNet lemmatization followed by whitespace tokenization.
- RNN uses sequence lengths read from checkpoint (raw 256, preprocessed 200); LSTM uses 256. The dynamic padding behavior is preserved, and a single sigmoid is applied to each model's binary logit. AI = 1, threshold = 0.5.
- M2's actual RNN classifier library is reused; M3's exact scratch LSTM layer and classifier are reproduced from its notebook. Strict state dictionary loading catches any mismatch. No `pickle.load()` is used for the M3 vocabulary, because that vocabulary is embedded in the checkpoint.

## Evaluation caveats and next steps

- M2 results are validation-only; M6 needs the fixed original test splits to calculate final RNN test metrics.
- M3's best-validation LSTM rows report test accuracy 94.006% raw and 94.908% preprocessed; test F1 94.256% raw and 95.048% preprocessed. They are separated as **provisional, teammate-reported** results. M3 evaluated test metrics for each experiment, rather than only after selecting one configuration; this is not the strictly untouched-test protocol required by the assignment. M6 must use a consistent protocol and acknowledge this limitation. Its reported inference time also includes the evaluation loop; it is not directly comparable with M7 single-text timings.
- M3 history and prediction filenames were overwritten across experiments; therefore, the provided per-variant history/figures may correspond to the final run, not the selected baseline. Request selected-baseline histories/curves from M3 rather than mislabeling them.
- M4/M5: supply BERT and RoBERTa validation-selected weights + exact model/head implementation and tokenizer for both input variants.
- M6: supply final consistent metrics, confusion matrices, plots, error analysis and timing protocol.
- The GitHub M1 file named `M1_HC3_Data_Preprocessing_FIXED.ipynb - Colab` is not a valid UTF-8 notebook; use the attached actual `.ipynb` and commit the correct file to the team repository.

## Verified local integration

- Real checkpoint smoke test: **4 of 4 available recurrent variants passed**, no failures. Strict model weight loading and matching vocabulary passed. Two BERT and two RoBERTa variants remain pending.
- Unit and integration tests: **9 passed** on Python 3.12.10 and PyTorch 2.15.0 CPU, using the actual checkpoints and NLTK resources. The single-text smoke tests validate the inference path, not classifier accuracy.
- Streamlit AppTest passed real RNN raw and LSTM preprocessed inference, confirmed predicted class/probability fields render, and verified the pending BERT slot is disabled.
- M3's ZIP and the extracted folder provided by the user both staged successfully. Actual selected files and SHA-256 hashes are recorded in `artifact_hashes.txt` after staging.

## M4 BERT handoff

- Both validation-selected fine-tuned checkpoints (epoch 2) use the required head, dropout 0.2, max length 128, and last two unfrozen encoder layers. Raw validation accuracy 0.991094; preprocessed 0.969138.
- M4 reported held-out test accuracy 0.991600 raw and 0.972830 preprocessed; F1 0.991537 and 0.972979. Results are in a separate table pending harmonized M6 results.
- The checkpoint is a delta: the exact saved base encoder and tokenizer are required. Setup stages only the necessary files and verifies the source run IDs.

- Current smoke test: 6/6 available configurations passed. For one stored test example per BERT variant, the new inference probability matched M4's saved prediction within 1e-12, with matching class. RoBERTa remains pending.

## M5 RoBERTa handoff

- Validation winners: raw fine-tuned epoch 1 (accuracy 0.996479), preprocessed fine-tuned epoch 2 (0.976595). Both use required head, dropout 0.2, last two encoder layers, max length 128.
- Reported test accuracy raw 0.995230, preprocessed 0.977289; F1 0.995199 and 0.977042. Both variants use the original base encoder and saved tokenizer.
- M4/M5 test prediction CSVs verified row-by-row for question IDs, labels, and model inputs for raw and preprocessed. M5 reports timing on Tesla T4 with batch size 32; M4 batch size 16. No harmonized M6 comparison is claimed.

- Current inference smoke test: 8/8 available checkpoints passed on CPU. For 3 stored examples per RoBERTa variant, all 6 labels match M5; maximum absolute probability difference was 0.01666, consistent with the different precision/runtime. M5 trained/evaluated with Transformers 5.24.1; M7 verification uses Transformers 4.48.3. These are smoke/parity checks, not a new test-set evaluation.
- The start_app.py launcher imports PyTorch before Streamlit and disables its file watcher to mitigate the reported torch reinitialization error.

## M6 final integration

See evaluation/README.md. Both selected LSTM checkpoints reevaluated on the exact 9,643 test rows; raw 90.2105%, preprocessed 94.9082%. Raw repeated in original order with batch 64 and matched the sorted batch 128 counts exactly. Original M6 LSTM metrics describe the incorrect run. M3 historical raw baseline discrepancy remains unresolved. All eight rows and corrected charts displayed; source files retained unchanged.
