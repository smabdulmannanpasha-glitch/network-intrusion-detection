"""Automated QA test suite for NIDS multi-class attack classification project.

Run:  python tests/test_qa.py   (from the project root, with .venv activated)
"""

from pathlib import Path
import sys
import json

# Allow imports from project root when run directly.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    MULTICLASS_LABELS,
    is_intrusion,
    mitigation_for,
    control_for,
)
from src.data import load_and_clean_split_multiclass  # noqa: F401

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODEL_PATH = RESULTS_DIR / "multiclass_rf_model.joblib"
KDD_TEST_PLUS = Path(__file__).resolve().parent.parent / "dataset" / "nslkdd" / "KDDTest+.txt"

FAILURES = []


def check(condition, msg):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {msg}")
    if not condition:
        FAILURES.append(msg)


def test_model_loads():
    """(a) Loading results/multiclass_rf_model.joblib without errors."""
    try:
        pipeline = joblib.load(MODEL_PATH)
        check(True, f"Model loaded from {MODEL_PATH}")
        return pipeline
    except Exception as exc:
        check(False, f"Model load failed: {exc}")
        return None


def test_predict_all_5_classes(pipeline):
    """(b) Predict on all 5 preset classes from KDDTest+.txt."""
    if pipeline is None:
        check(False, "Skipping 5-class prediction (model not loaded)")
        return

    split = load_and_clean_split_multiclass(KDD_TEST_PLUS)
    df = split.features.copy()
    df["attack_category"] = split.target.values

    all_ok = True
    for cat in MULTICLASS_LABELS:
        sub = df[df["attack_category"] == cat]
        if len(sub) == 0:
            check(False, f"No test rows found for class '{cat}'")
            all_ok = False
            continue
        row = sub.iloc[0].drop(labels="attack_category").to_dict()
        row_df = pd.DataFrame([row])
        # Ensure column order matches training features.
        row_df = row_df.loc[:, list(FEATURE_COLUMNS)]

        try:
            preds = pipeline.predict(row_df)
            proba = pipeline.predict_proba(row_df)
            pred = preds[0]
            prob_sum = float(np.sum(proba[0]))
            classes = list(pipeline.named_steps["classifier"].classes_)
            prob_dict = {str(c): float(p) for c, p in zip(classes, proba[0])}

            valid_label = pred in MULTICLASS_LABELS
            prob_sum_ok = abs(prob_sum - 1.0) < 1e-6
            mitigation_ok = bool(mitigation_for(pred)) and len(mitigation_for(pred)) > 0

            check(
                valid_label and prob_sum_ok and mitigation_ok,
                f"Class '{cat}': pred={pred} (label_ok={valid_label}), "
                f"prob_sum={prob_sum:.6f} (ok={prob_sum_ok}), "
                f"mitigation='{mitigation_for(pred)}' (ok={mitigation_ok})",
            )
            if not (valid_label and prob_sum_ok and mitigation_ok):
                all_ok = False
        except Exception as exc:
            check(False, f"Prediction failed for class '{cat}': {exc}")
            all_ok = False

    check(all_ok, "All 5 classes predicted with valid labels, probability sums, and mitigation rules")


def test_malformed_csv_handling(pipeline):
    """(c) Malformed/missing-column CSV batch -> graceful error handling."""
    if pipeline is None:
        check(False, "Skipping malformed CSV test (model not loaded)")
        return

    # Build a DataFrame missing several required feature columns.
    bad_df = pd.DataFrame(
        [
            {"duration": 0, "protocol_type": "tcp", "src_bytes": 100},
            {"duration": 1, "service": "http", "dst_bytes": 200},
        ]
    )

    # Reproduce app.py's _to_dataframe logic to verify graceful handling.
    def _to_dataframe(rows):
        df = pd.DataFrame(rows)
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        for col in CATEGORICAL_COLUMNS:
            df[col] = df[col].astype(str).str.strip()
        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        return df.loc[:, list(FEATURE_COLUMNS)]

    try:
        df_clean = _to_dataframe(bad_df.to_dict("records"))
        preds = pipeline.predict(df_clean)
        proba = pipeline.predict_proba(df_clean)
        check(True, f"Malformed CSV handled gracefully: {len(preds)} predictions, no crash")
    except Exception as exc:
        check(False, f"Malformed CSV caused unhandled crash: {exc}")


def test_artifacts_exist():
    """(d) All PNG/JSON/CSV metric files referenced in src/app.py exist on disk."""
    referenced = [
        ("multiclass_confusion_matrix.png", RESULTS_DIR / "multiclass_confusion_matrix.png"),
        ("multiclass_top_features.png", RESULTS_DIR / "multiclass_top_features.png"),
        ("multiclass_metrics.json", RESULTS_DIR / "multiclass_metrics.json"),
        ("multiclass_metrics.csv", RESULTS_DIR / "multiclass_metrics.csv"),
    ]
    all_exist = True
    for name, path in referenced:
        exists = path.is_file()
        check(exists, f"Artifact '{name}' exists at {path}")
        if not exists:
            all_exist = False
    check(all_exist, "All referenced PNG/JSON/CSV artifacts present")


def main():
    print("=" * 60)
    print("NIDS QA Test Suite")
    print("=" * 60)

    pipeline = test_model_loads()
    print()
    test_predict_all_5_classes(pipeline)
    print()
    test_malformed_csv_handling(pipeline)
    print()
    test_artifacts_exist()

    print()
    print("=" * 60)
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)} failure(s))")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("RESULT: PASS (all checks passed)")
        sys.exit(0)


if __name__ == "__main__":
    main()
