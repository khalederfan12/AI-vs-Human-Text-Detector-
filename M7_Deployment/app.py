"""Run from the project directory: streamlit run app.py"""
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from comparison import METRICS, read_comparison
from inference import ROOT, Detector, load_manifest, readiness

st.set_page_config(page_title="AI vs Human | Text Detector", page_icon="◉", layout="wide")

st.markdown("""<style>
.stApp {background: #f6f8fb; color: #142336;}
[data-testid="stMetric"] {background:#fff;border:1px solid #dce5ef;border-radius:14px;padding:16px;}
[data-testid="stSidebar"] {background: #edf3f9;}
.stButton button[kind="primary"] {background:#2456a6;border-color:#2456a6;color:white;}
</style>""", unsafe_allow_html=True)

st.title("AI vs Human Text Detector")
st.caption("HC3 English · Deep Learning Final Project")

@st.cache_resource(show_spinner=False)
def get_detector(model_id, config, artifact_signature):
    return Detector(config, device="cpu")


def signature(config):
    files = []
    for key in ("checkpoint", "vocabulary", "tokenizer_path", "base_encoder"):
        if config.get(key):
            path = ROOT / config[key]
            candidates = [path] if path.is_file() else list(path.rglob("*")) if path.is_dir() else []
            files.extend((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in candidates if p.is_file())
    return tuple(sorted(files))


try:
    configs = load_manifest()
except Exception as e:
    st.error(f"Cannot read model registry: {e}")
    st.stop()

detect_tab, compare_tab, integration_tab = st.tabs(["Detect text", "Model comparison", "Model status"])
with detect_tab:
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.subheader("Analyze English text")
        architecture = st.selectbox("Model architecture", ["RNN", "LSTM", "BERT", "RoBERTa"])
        variant = st.radio("Input variant", ["raw", "preprocessed"], horizontal=True, format_func=lambda v: v.capitalize())
        matches = [m for m in configs if m["architecture"] == architecture and m["variant"] == variant]
        config = matches[0] if matches else None
        if len(matches) > 1:
            selected_id = st.selectbox("Configuration", [x["id"] for x in matches])
            config = next(m for m in matches if m["id"] == selected_id)
        text = st.text_area("Text to analyze", placeholder="Paste an English paragraph here…", height=230)
        st.caption(f"{len(text.split())} words · {len(text)} characters")
        issues = readiness(config) if config else ["No configuration registered."]
        if issues:
            st.warning("Model not ready. " + " ".join(issues))
        run = st.button("Analyze text", type="primary", disabled=bool(issues) or not text.strip(), use_container_width=True)
        if run:
            st.session_state.pop("prediction", None)
            try:
                with st.spinner("Loading the trained model and analyzing text…"):
                    result = get_detector(config["id"], config, signature(config)).predict(text)
                    st.session_state["prediction"] = (config["id"], text, asdict(result))
            except Exception as e:
                st.error(f"Inference could not run: {e}")
    with right:
        st.subheader("Prediction")
        current = st.session_state.get("prediction")
        if not issues and current and config and current[:2] == (config["id"], text):
            result = current[2]
            st.metric("Predicted class", result["label"])
            st.metric("AI probability", f'{result["ai_probability"]:.1%}')
            st.progress(result["ai_probability"])
            st.caption(f'Human probability: {1-result["ai_probability"]:.1%} · Threshold: {result["threshold"]:.2f}')
            st.metric("Single-text inference", f'{result["inference_ms"]:.1f} ms')
            st.caption("Includes text preparation and forward pass; excludes initial model loading.")
        else:
            st.info("Choose an available trained model and enter text to see its prediction here.")
        st.warning("Predictions are model estimates, not proof of authorship. HC3 is not representative of every modern AI model or writing domain.")

with compare_tab:
    st.subheader("Held-out test results")
    st.caption("Validation-selected configurations on HC3 English. AI-generated text is the positive class.")
    try:
        rows = read_comparison(ROOT / "comparison.csv")
    except (ValueError, OSError) as e:
        st.error(f"Invalid evaluation file: {e}")
        rows = []
    if rows:
        df = pd.DataFrame(rows)
        st.caption(f"{len(rows)} of 8 model/input combinations provided. Six rows are from M6; both LSTM rows were recomputed using deployed checkpoints.")
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={
            **{m: st.column_config.NumberColumn(m.replace('_', ' ').title(), format="%.4f") for m in METRICS},
            "inference_ms": st.column_config.NumberColumn("Inference (ms)", format="%.2f"),
        })
        metric = st.selectbox("Compare metric", list(METRICS) + ["inference_ms"], format_func=lambda m: m.replace("_", " ").title())
        st.bar_chart(df.pivot(index="model", columns="variant", values=metric))
        st.warning("Reported timing is not a controlled speed benchmark: hardware, batching and precision differ. LSTM timing is M3's original baseline timing, not the CPU rerun.")
        st.caption("LSTM raw checkpoint reproduced 90.21% accuracy twice; M3's historical log reports 94.01%. Preprocessed reproduces 94.91%. See evaluation/README.md.")
        with st.expander("Error breakdown and test subsets"):
            for filename, title in [("fp_fn_counts.csv","False positives / false negatives"),("accuracy_by_topic.csv","Accuracy by source"),("accuracy_by_length.csv","Accuracy by length tercile")]:
                path = ROOT / "evaluation" / filename
                if path.is_file():
                    st.markdown("**" + title + "**")
                    st.dataframe(pd.read_csv(path, index_col=0), use_container_width=True)
    else:
        st.info("No final M6 test results have been supplied yet. Add the M6 comparison CSV to populate this view.")
    validation_path = ROOT / "validation_selection.csv"
    if validation_path.is_file():
        st.subheader("Validation-selected checkpoints")
        st.caption("M2, M4 and M5 selected on validation accuracy; M3 selected on validation F1. Different selection metrics are not directly comparable.")
        st.dataframe(pd.read_csv(validation_path), hide_index=True, use_container_width=True)
    provisional_path = ROOT / "team_reported_test.csv"
    if not rows and provisional_path.is_file():
        st.subheader("M3 reported test results (provisional)")
        st.caption("Validation-selected LSTM runs from the M3 results CSV; not harmonized M6 evaluation. M3 evaluated test data for each experiment, and the reported timing includes its evaluation loop. Do not compare these times directly with other models.")
        try:
            provisional = read_comparison(provisional_path)
            st.dataframe(pd.DataFrame(provisional), hide_index=True, use_container_width=True)
        except (ValueError, OSError) as e:
            st.error(f"Invalid M3 results: {e}")
    bert_path = ROOT / "m4_reported_test.csv"
    if not rows and bert_path.is_file():
        st.subheader("M4 reported BERT test results")
        st.caption("M4 locked validation-selected checkpoints before test evaluation. Timing was measured in batches on Tesla T4; not harmonized with M6 or local CPU inference.")
        try:
            st.dataframe(pd.DataFrame(read_comparison(bert_path)), hide_index=True, use_container_width=True)
        except (ValueError, OSError) as e:
            st.error(f"Invalid M4 results: {e}")
    roberta_path = ROOT / "m5_reported_test.csv"
    if not rows and roberta_path.is_file():
        st.subheader("M5 reported RoBERTa test results")
        st.caption("M5 selected on validation accuracy before test evaluation. Timing was measured in batches of 32 on Tesla T4; not harmonized with M6 or local CPU inference.")
        try:
            st.dataframe(pd.DataFrame(read_comparison(roberta_path)), hide_index=True, use_container_width=True)
        except (ValueError, OSError) as e:
            st.error(f"Invalid M5 results: {e}")
    st.subheader("Experiment figures")
    figure_paths = sorted(p for p in (ROOT / "figures").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if figure_paths:
        for path in sorted(figure_paths, key=lambda p: (not p.name.startswith("m6_"), p.name)):
            st.image(str(path), caption=path.stem.replace("_", " ").title(), use_container_width=True)
    else:
        st.caption("Awaiting confusion matrices, training/validation curves, and learning-rate plots from M6.")

with integration_tab:
    st.subheader("Checkpoint integration")
    st.caption("Artifact presence is checked here; an actual inference smoke test is required before final submission.")
    status = []
    for config in configs:
        problems = readiness(config)
        status.append({"Model": config["architecture"], "Variant": config["variant"], "Status": "Artifacts present" if not problems else "Pending", "Details": "; ".join(problems) or "Ready for inference smoke test"})
    st.dataframe(pd.DataFrame(status), hide_index=True, use_container_width=True)
    if st.button("Clear loaded models and refresh status"):
        get_detector.clear()
        st.session_state.pop("prediction", None)
        st.rerun()
