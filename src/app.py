"""Streamlit dashboard for Network Intrusion Detection & Multi-Class Attack Classification.

Run:  streamlit run src/app.py   (from the project root)

Loads the trained pipeline from results/multiclass_rf_model.joblib using paths
relative to this file so it works on Linux (e.g. Streamlit Community Cloud).
"""

from pathlib import Path
import sys

# Allow imports when run as `streamlit run src/app.py` from the project root.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    ATTACK_LABEL,
    BENIGN_LABEL,
    CATEGORICAL_COLUMNS,
    CLASS_NAMES,
    DIFFICULTY_COLUMN,
    FEATURE_COLUMNS,
    MULTICLASS_LABELS,
    NUMERIC_COLUMNS,
    RAW_LABEL_COLUMN,
    control_for,
    is_intrusion,
    map_raw_label_to_category,
    mitigation_for,
)
from src.data import load_and_clean_split_multiclass

# ---------------------------------------------------------------------------
# Paths (relative to this file -> portable to Linux cloud)
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_PATH = RESULTS_DIR / "multiclass_rf_model.joblib"
KDD_TEST_PLUS = DATASET_DIR / "nslkdd" / "KDDTest+.txt"

METRICS_JSON = RESULTS_DIR / "multiclass_metrics.json"
METRICS_CSV = RESULTS_DIR / "multiclass_metrics.csv"
CONFUSION_PNG = RESULTS_DIR / "multiclass_confusion_matrix.png"
FEATURE_PNG = RESULTS_DIR / "multiclass_top_features.png"

# Categorical defaults (most common NSL-KDD values)
CAT_DEFAULTS = {"protocol_type": "tcp", "service": "http", "flag": "SF"}

# A small, interpretable subset of features exposed as manual inputs.
KEY_NUMERIC = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_serror_rate",
]
KEY_CATEGORICAL = ["protocol_type", "service", "flag"]


@st.cache_resource
def load_pipeline():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def _default_row() -> dict:
    row = {}
    for col in FEATURE_COLUMNS:
        row[col] = CAT_DEFAULTS.get(col, 0)
    return row


def _to_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = CAT_DEFAULTS.get(col, 0)
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df.loc[:, list(FEATURE_COLUMNS)]


def _predict(df: pd.DataFrame, pipeline):
    classes = list(pipeline.named_steps["classifier"].classes_)
    preds = pipeline.predict(df)
    proba = pipeline.predict_proba(df)
    results = []
    for i, pred in enumerate(preds):
        prob_dict = {}
        try:
            for cls, p in zip(classes, proba[i]):
                prob_dict[cls] = float(p)
        except ValueError:
            prob_dict = {str(pred): 1.0}
        conf = float(prob_dict.get(pred, 0.0))
        results.append(
            {
                "prediction": pred,
                "confidence": conf,
                "is_intrusion": is_intrusion(pred),
                "control": control_for(pred),
                "mitigation": mitigation_for(pred),
                "probabilities": prob_dict,
            }
        )
    return results


def _sample_presets():
    """Pick one representative KDDTest+ row per attack category."""
    if not KDD_TEST_PLUS.exists():
        return {}
    split = load_and_clean_split_multiclass(KDD_TEST_PLUS)
    df = split.features.copy()
    df["attack_category"] = split.target.values
    presets = {}
    for cat in MULTICLASS_LABELS:
        sub = df[df["attack_category"] == cat]
        if len(sub):
            row = sub.iloc[0].drop(labels="attack_category").to_dict()
            presets[cat] = row
    return presets


def _render_prediction(res: dict) -> None:
    category = res["prediction"]
    confidence = res["confidence"]
    is_intr = res["is_intrusion"]

    if is_intr:
        st.error("INTRUSION DETECTED")
    else:
        st.success("SAFE — Normal traffic")

    st.metric("Attack Category", category)
    st.metric("Confidence", f"{confidence * 100:.1f}%")
    st.markdown(f"**Recommended Control:** {res['control']}")
    st.info(f"**Mitigation:** {res['mitigation']}")

    with st.expander("Class probability scores"):
        prob_df = pd.DataFrame(
            [
                {"Class": k, "Probability": v}
                for k, v in sorted(res["probabilities"].items(), key=lambda x: -x[1])
            ]
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)


def _render_evaluation_panel() -> None:
    st.subheader("Evaluation Results (saved to results/)")
    c1, c2 = st.columns(2)
    with c1:
        if CONFUSION_PNG.exists():
            st.image(str(CONFUSION_PNG), caption="Multi-Class Confusion Matrix", use_container_width=True)
        else:
            st.caption("multiclass_confusion_matrix.png not found.")
    with c2:
        if FEATURE_PNG.exists():
            st.image(str(FEATURE_PNG), caption="Top Feature Importances", use_container_width=True)
        else:
            st.caption("multiclass_top_features.png not found.")

    if METRICS_JSON.exists():
        with open(METRICS_JSON, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        m = metrics["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m['accuracy']:.4f}")
        c2.metric("F1 (macro)", f"{m['f1_macro']:.4f}")
        c3.metric("F1 (weighted)", f"{m['f1_weighted']:.4f}")
        c4.metric("Train time (s)", f"{metrics['model']['train_seconds']:.3f}")

    st.markdown("### Per-Class Metrics")
    if METRICS_CSV.exists():
        mdf = pd.read_csv(METRICS_CSV)
        st.dataframe(mdf, use_container_width=True, hide_index=True)
    elif METRICS_JSON.exists():
        rows = []
        for cat, pc in metrics["per_class"].items():
            rows.append(
                {
                    "class": cat,
                    "precision": round(pc["precision"], 4),
                    "recall": round(pc["recall"], 4),
                    "f1": round(pc["f1"], 4),
                    "support": pc["support"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="NIDS — Attack Classification",
        page_icon="",
        layout="wide",
    )

    st.title("Network Intrusion Detection & Attack Classification")
    st.caption(
        "NSL-KDD  •  Random Forest (class_weight='balanced')  •  "
        "Classes: Normal, DoS, Probe, R2L, U2R"
    )

    pipeline = load_pipeline()
    if pipeline is None:
        st.warning(
            "Trained model not found. Run `python -m src.train --multiclass` first "
            f"to generate `{MODEL_PATH.name}`."
        )
        st.stop()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Single Packet", "Batch CSV", "Evaluation Results"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Attack Categories")
    for cat in MULTICLASS_LABELS:
        tag = "Intrusion" if is_intrusion(cat) else "Benign"
        st.sidebar.markdown(f"- **{cat}** ({tag})")

    presets = _sample_presets()

    if page == "Single Packet":
        st.subheader("Test a Single Network Packet")

        # Initialize session state for preset results
        if "preset_cat" not in st.session_state:
            st.session_state["preset_cat"] = None
        if "preset_row" not in st.session_state:
            st.session_state["preset_row"] = None
        if "preset_result" not in st.session_state:
            st.session_state["preset_result"] = None

        # --- 5 preset buttons side by side ---
        st.write("**Quick test — click an attack category:**")
        cols = st.columns(5)
        for i, cat in enumerate(MULTICLASS_LABELS):
            with cols[i]:
                if st.button(cat, key=f"preset_btn_{cat}", use_container_width=True):
                    if cat in presets and presets[cat]:
                        row = presets[cat]
                        df = _to_dataframe([row])
                        res = _predict(df, pipeline)[0]
                        st.session_state["preset_cat"] = cat
                        st.session_state["preset_row"] = row
                        st.session_state["preset_result"] = res

        # Display preset result if available
        if st.session_state["preset_result"] is not None:
            st.divider()
            st.subheader(f"Preset: {st.session_state['preset_cat']}")
            _render_prediction(st.session_state["preset_result"])
            # Probability bar chart
            res = st.session_state["preset_result"]
            prob_df = pd.DataFrame(
                [
                    {"Class": k, "Probability": v}
                    for k, v in sorted(res["probabilities"].items(), key=lambda x: -x[1])
                ]
            )
            st.bar_chart(prob_df.set_index("Class"))
            with st.expander("Input features used (preset)"):
                st.json(st.session_state["preset_row"])

        st.divider()

        # --- Manual input section (independent, does not reset on preset clicks) ---
        st.write("**Manual input — adjust key features:**")
        manual_mode = st.radio(
            "Input method",
            ["Sample preset (selectbox)", "Manual input"],
            horizontal=True,
            key="manual_input_mode_radio",
        )

        row = _default_row()

        if manual_mode == "Sample preset (selectbox)" and presets:
            choice = st.selectbox(
                "Choose a sample row", list(presets.keys()), key="manual_preset_selectbox"
            )
            if st.button("Load preset", key="manual_load_preset_btn"):
                row = presets[choice]
                st.session_state["manual_row"] = row
        else:
            st.write("Adjust key features (remaining features use defaults):")
            col_n, col_c = st.columns(2)
            with col_n:
                for col in KEY_NUMERIC:
                    row[col] = st.number_input(
                        col,
                        value=float(_default_row()[col]),
                        step=1.0,
                        format="%.4f",
                        key=f"manual_num_{col}",
                    )
            with col_c:
                for col in KEY_CATEGORICAL:
                    row[col] = st.selectbox(
                        col,
                        options=["tcp", "udp", "icmp"] if col == "protocol_type"
                        else ["http", "ftp_data", "smtp", "dns", "other", "private"]
                        if col == "service"
                        else ["SF", "S0", "REJ", "RSTO", "RSTR", "SH", "S1", "S2", "S3", "OTH"],
                        index=0,
                        key=f"manual_cat_{col}",
                    )
            st.session_state["manual_row"] = row

        if st.button("Predict packet", type="primary", key="manual_predict_btn"):
            df = _to_dataframe([row])
            res = _predict(df, pipeline)[0]
            st.divider()
            st.subheader("Prediction Result (manual input)")
            _render_prediction(res)
            with st.expander("Input features used (manual)"):
                st.json(df.iloc[0].to_dict())

    elif page == "Batch CSV":
        st.subheader("Batch CSV Prediction")
        st.write(
            "Upload a CSV containing NSL-KDD feature columns (no header row needed "
            "for standard NSL-KDD files with 41/42/43 columns)."
        )

        # --- Sample batch button ---
        if st.button(
            "Load sample KDDTest+ batch (first 100 rows)",
            key="load_sample_batch_btn",
            use_container_width=True,
        ):
            try:
                df_sample = pd.read_csv(KDD_TEST_PLUS, header=None, nrows=100)
                ncols = df_sample.shape[1]
                if ncols == 43:
                    df_sample.columns = list(FEATURE_COLUMNS) + [
                        RAW_LABEL_COLUMN,
                        DIFFICULTY_COLUMN,
                    ]
                elif ncols == 42:
                    df_sample.columns = list(FEATURE_COLUMNS) + [RAW_LABEL_COLUMN]
                else:
                    df_sample.columns = list(FEATURE_COLUMNS)
                st.session_state["batch_df"] = df_sample
                st.session_state["batch_filename"] = "KDDTest+ sample (first 100 rows)"
            except Exception as exc:
                st.error(f"Failed to load sample batch: {exc}")

        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            try:
                # First try with header (for CSVs that have one).
                df_in = pd.read_csv(uploaded)
                # Detect headerless NSL-KDD: FEATURE_COLUMNS not present and
                # column count matches 41/42/43.
                if not all(c in df_in.columns for c in FEATURE_COLUMNS) and df_in.shape[
                    1
                ] in (41, 42, 43):
                    uploaded.seek(0)
                    df_in = pd.read_csv(uploaded, header=None)
                    ncols = df_in.shape[1]
                    if ncols == 43:
                        df_in.columns = list(FEATURE_COLUMNS) + [
                            RAW_LABEL_COLUMN,
                            DIFFICULTY_COLUMN,
                        ]
                    elif ncols == 42:
                        df_in.columns = list(FEATURE_COLUMNS) + [RAW_LABEL_COLUMN]
                    else:
                        df_in.columns = list(FEATURE_COLUMNS)
                filename = uploaded.name
            except Exception:
                uploaded.seek(0)
                df_in = pd.read_csv(uploaded, header=None)
                ncols = df_in.shape[1]
                if ncols == 43:
                    df_in.columns = list(FEATURE_COLUMNS) + [
                        RAW_LABEL_COLUMN,
                        DIFFICULTY_COLUMN,
                    ]
                elif ncols == 42:
                    df_in.columns = list(FEATURE_COLUMNS) + [RAW_LABEL_COLUMN]
                else:
                    df_in.columns = list(FEATURE_COLUMNS)
                filename = uploaded.name
        elif "batch_df" in st.session_state:
            df_in = st.session_state["batch_df"]
            filename = st.session_state.get("batch_filename", "sample batch")
        else:
            df_in = None
            filename = None

        if df_in is not None:
            try:
                # Keep only feature columns for prediction.
                X = df_in.loc[:, list(FEATURE_COLUMNS)]
                results = _predict(X, pipeline)
                out = df_in.copy()
                out["prediction"] = [r["prediction"] for r in results]
                out["confidence"] = [round(r["confidence"], 4) for r in results]
                out["is_intrusion"] = [r["is_intrusion"] for r in results]
                out["control"] = [r["control"] for r in results]
                st.success(f"Processed {len(out)} rows from {filename}.")
                st.dataframe(out, use_container_width=True)
                csv = out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download predictions CSV", csv, "predictions.csv", "text/csv"
                )
            except Exception as exc:
                st.error(f"Failed to process CSV: {exc}")

    elif page == "Evaluation Results":
        _render_evaluation_panel()


if __name__ == "__main__":
    main()
