"""Train and evaluate Decision Tree and Random Forest intrusion detectors.

Includes both the original binary pipeline (BENIGN vs ATTACK) and a
multi-class attack-classification pipeline (Normal, DoS, Probe, R2L, U2R)
trained with ``RandomForestClassifier(class_weight='balanced')``.
"""

from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

# Allow running either as `python src/train.py` or `python -m src.train`.
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DATASET_DIR,
    MULTICLASS_LABELS,
    RANDOM_STATE,
    RESULTS_DIR,
    control_for,
    is_intrusion,
    map_raw_label_to_category,
    mitigation_for,
)
from src.data import (
    MultiClassSplit,
    build_preprocessor,
    load_and_clean_split,
    load_and_clean_split_multiclass,
    resolve_dataset_paths,
)
from src.evaluate import (
    ModelEvaluation,
    evaluate_predictions,
    save_comparison_plot,
    save_confusion_matrix_plot,
    save_confusion_matrix_plot_multiclass,
    save_feature_importance_plot,
    save_feature_importance_plot_multiclass,
    save_multiclass_metrics_json,
    save_multiclass_report_md,
    save_reports,
)


def build_model_specs() -> list[tuple[str, str, object]]:
    """Return uniform (slug, display_name, estimator) definitions to train."""
    return [
        (
            "decision_tree",
            "Decision Tree",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
        (
            "random_forest",
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]


def run_pipeline(
    dataset_dir: Path = DATASET_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[ModelEvaluation]:
    """Load NSL-KDD splits, train models, and write evaluation artifacts."""
    results_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = resolve_dataset_paths(dataset_dir)

    print(f"Loading train data: {train_path}")
    train_split = load_and_clean_split(train_path)
    print(
        f"  Rows: {train_split.clean_rows:,} "
        f"(BENIGN={train_split.benign_count:,}, ATTACK={train_split.attack_count:,})"
    )

    print(f"Loading test data:  {test_path}")
    test_split = load_and_clean_split(test_path)
    print(
        f"  Rows: {test_split.clean_rows:,} "
        f"(BENIGN={test_split.benign_count:,}, ATTACK={test_split.attack_count:,})"
    )

    evaluations: list[ModelEvaluation] = []
    best_eval: ModelEvaluation | None = None
    best_pipeline: Pipeline | None = None

    for slug, name, classifier in build_model_specs():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )

        start = time.perf_counter()
        pipeline.fit(train_split.features, train_split.target)
        train_seconds = time.perf_counter() - start

        y_pred = pipeline.predict(test_split.features)
        ev = evaluate_predictions(
            slug=slug,
            name=name,
            y_true=test_split.target,
            y_pred=y_pred,
            train_seconds=train_seconds,
        )
        evaluations.append(ev)

        if best_eval is None or ev.f1_attack > best_eval.f1_attack:
            best_eval = ev
            best_pipeline = pipeline

        save_confusion_matrix_plot(
            ev, results_dir / f"{slug}_confusion_matrix.png"
        )
        print(f"\n=== {name} ===")
        print(f"Accuracy:           {ev.accuracy:.4f}")
        print(f"Precision (ATTACK): {ev.precision_attack:.4f}")
        print(f"Recall (ATTACK):    {ev.recall_attack:.4f}")
        print(f"F1-Score (ATTACK):  {ev.f1_attack:.4f}")
        print(f"Train time:         {ev.train_seconds:.3f}s")
        print(ev.classification_report)

    save_comparison_plot(evaluations, results_dir / "model_comparison.png")
    if best_pipeline is not None and best_eval is not None:
        save_feature_importance_plot(
            best_pipeline,
            best_eval.name,
            results_dir / "top_features.png",
        )
    save_reports(train_split, test_split, evaluations, results_dir)
    print(f"Saved evaluation results and charts to: {results_dir}")
    return evaluations


# ---------------------------------------------------------------------------
# Multi-class attack classification pipeline
# ---------------------------------------------------------------------------
MULTICLASS_MODEL_FILENAME = "multiclass_rf_model.joblib"
MULTICLASS_METRICS_JSON = "multiclass_metrics.json"
MULTICLASS_METRICS_CSV = "multiclass_metrics.csv"
MULTICLASS_CONFUSION_PNG = "multiclass_confusion_matrix.png"
MULTICLASS_FEATURE_PNG = "multiclass_top_features.png"
MULTICLASS_REPORT_MD = "evaluation_report_multiclass.md"


def _resolve_test_path(dataset_dir: Path, filename: str) -> Path:
    p = dataset_dir / "nslkdd" / filename
    if not p.is_file():
        p = dataset_dir / filename
    return p


def run_multiclass_pipeline(
    dataset_dir: Path = DATASET_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Train RandomForest(class_weight='balanced') for 5-class attack classification.

    Trains on KDDTrain+, evaluates on KDDTest+ (and KDDTest-21 when present),
    and persists the model + preprocessor plus evaluation artifacts to results/.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    train_path, _ = resolve_dataset_paths(dataset_dir)
    test_path = _resolve_test_path(dataset_dir, "KDDTest+.txt")
    test21_path = _resolve_test_path(dataset_dir, "KDDTest-21.txt")

    print(f"Loading train data: {train_path}")
    train_split: MultiClassSplit = load_and_clean_split_multiclass(train_path)
    print(f"  Rows: {train_split.clean_rows:,}")
    for cat in MULTICLASS_LABELS:
        print(f"    {cat}: {train_split.class_counts[cat]:,}")

    print(f"Loading test data:  {test_path}")
    test_split: MultiClassSplit = load_and_clean_split_multiclass(test_path)
    print(f"  Rows: {test_split.clean_rows:,}")
    for cat in MULTICLASS_LABELS:
        print(f"    {cat}: {test_split.class_counts[cat]:,}")

    classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )

    start = time.perf_counter()
    pipeline.fit(train_split.features, train_split.target)
    train_seconds = time.perf_counter() - start

    labels = list(MULTICLASS_LABELS)
    y_pred = pipeline.predict(test_split.features)
    cm = confusion_matrix(test_split.target, y_pred, labels=labels)
    report = classification_report(
        test_split.target, y_pred, labels=labels, digits=4, zero_division=0
    )

    accuracy = float(accuracy_score(test_split.target, y_pred))
    precision_macro = float(precision_score(test_split.target, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(test_split.target, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(test_split.target, y_pred, average="macro", zero_division=0))
    precision_weighted = float(precision_score(test_split.target, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(test_split.target, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(test_split.target, y_pred, average="weighted", zero_division=0))

    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        test_split.target, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class_support = {cat: int((test_split.target == cat).sum()) for cat in labels}
    per_class = {}
    for i, cat in enumerate(labels):
        per_class[cat] = {
            "precision": float(per_class_precision[i]),
            "recall": float(per_class_recall[i]),
            "f1": float(per_class_f1[i]),
            "support": per_class_support[cat],
        }

    # Persist model + preprocessor
    model_path = results_dir / MULTICLASS_MODEL_FILENAME
    joblib.dump(pipeline, model_path)
    print(f"Saved model + preprocessor to: {model_path}")

    # Plots
    save_confusion_matrix_plot_multiclass(
        cm, labels, results_dir / MULTICLASS_CONFUSION_PNG
    )
    save_feature_importance_plot_multiclass(
        pipeline,
        train_split.features.columns.tolist(),
        results_dir / MULTICLASS_FEATURE_PNG,
    )
    print(f"Saved: {MULTICLASS_CONFUSION_PNG}")
    print(f"Saved: {MULTICLASS_FEATURE_PNG}")

    # CSV metrics
    csv_rows = []
    for cat in labels:
        pc = per_class[cat]
        csv_rows.append(
            {
                "class": cat,
                "precision": round(pc["precision"], 4),
                "recall": round(pc["recall"], 4),
                "f1": round(pc["f1"], 4),
                "support": pc["support"],
                "intrusion": is_intrusion(cat),
                "mitigation": mitigation_for(cat),
                "control": control_for(cat),
            }
        )
    csv_rows.append(
        {
            "class": "MACRO_AVG",
            "precision": round(precision_macro, 4),
            "recall": round(recall_macro, 4),
            "f1": round(f1_macro, 4),
            "support": "",
            "intrusion": "",
            "mitigation": "",
            "control": "",
        }
    )
    csv_rows.append(
        {
            "class": "WEIGHTED_AVG",
            "precision": round(precision_weighted, 4),
            "recall": round(recall_weighted, 4),
            "f1": round(f1_weighted, 4),
            "support": "",
            "intrusion": "",
            "mitigation": "",
            "control": "",
        }
    )
    csv_rows.append(
        {
            "class": "ACCURACY",
            "precision": round(accuracy, 4),
            "recall": "",
            "f1": "",
            "support": "",
            "intrusion": "",
            "mitigation": "",
            "control": "",
        }
    )
    pd.DataFrame(csv_rows).to_csv(results_dir / MULTICLASS_METRICS_CSV, index=False)

    # JSON payload
    payload = {
        "dataset": {
            "train": {
                "raw_rows": train_split.raw_rows,
                "clean_rows": train_split.clean_rows,
                "class_counts": train_split.class_counts,
            },
            "test": {
                "raw_rows": test_split.raw_rows,
                "clean_rows": test_split.clean_rows,
                "class_counts": test_split.class_counts,
            },
        },
        "model": {
            "algorithm": "RandomForestClassifier",
            "class_weight": "balanced",
            "n_estimators": 200,
            "random_state": RANDOM_STATE,
            "train_seconds": round(train_seconds, 3),
        },
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision_macro": round(precision_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "precision_weighted": round(precision_weighted, 4),
            "recall_weighted": round(recall_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
        },
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "classification_report": report,
    }
    save_multiclass_metrics_json(payload, results_dir / MULTICLASS_METRICS_JSON)
    save_multiclass_report_md(
        train_split, test_split, payload, results_dir / MULTICLASS_REPORT_MD
    )

    # Optional KDDTest-21 evaluation (fast sanity check)
    if test21_path.is_file():
        print(f"Loading test-21 data: {test21_path}")
        test21_split: MultiClassSplit = load_and_clean_split_multiclass(test21_path)
        y_pred21 = pipeline.predict(test21_split.features)
        acc21 = float(accuracy_score(test21_split.target, y_pred21))
        f1_21 = float(f1_score(test21_split.target, y_pred21, average="macro", zero_division=0))
        print(f"KDDTest-21 -> Accuracy: {acc21:.4f}  F1(macro): {f1_21:.4f}")
        payload["test21"] = {
            "raw_rows": test21_split.raw_rows,
            "clean_rows": test21_split.clean_rows,
            "class_counts": test21_split.class_counts,
            "accuracy": round(acc21, 4),
            "f1_macro": round(f1_21, 4),
        }
        save_multiclass_metrics_json(payload, results_dir / MULTICLASS_METRICS_JSON)

    print("\n=== Multi-Class Random Forest Results ===")
    print(f"Accuracy:           {accuracy:.4f}")
    print(f"F1 (macro):         {f1_macro:.4f}")
    print(f"F1 (weighted):      {f1_weighted:.4f}")
    print(f"Train time:         {train_seconds:.3f}s")
    print(report)
    print(f"Saved evaluation results to: {results_dir}")
    return payload


def main() -> None:
    """Entry point for training and evaluating intrusion detection models.

    Run ``python -m src.train`` for the binary pipeline, or
    ``python -m src.train --multiclass`` for the 5-class attack classifier.
    """
    if "--multiclass" in sys.argv:
        run_multiclass_pipeline()
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
