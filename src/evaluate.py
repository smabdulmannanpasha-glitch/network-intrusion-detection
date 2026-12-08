"""Evaluation metrics, plots, and summary report generation."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots render cleanly without a display window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import ATTACK_LABEL, BENIGN_LABEL, CLASS_NAMES
from src.data import DatasetSplit


@dataclass(frozen=True)
class ModelEvaluation:
    """Evaluation metrics and confusion matrix for a trained classifier."""

    slug: str
    name: str
    accuracy: float
    precision_attack: float
    recall_attack: float
    f1_attack: float
    precision_weighted: float
    recall_weighted: float
    f1_weighted: float
    confusion_matrix: list[list[int]]
    classification_report: str
    train_seconds: float


def evaluate_predictions(
    slug: str,
    name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    train_seconds: float,
) -> ModelEvaluation:
    """Compute binary (ATTACK positive), weighted metrics, and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_NAMES))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_NAMES),
        digits=4,
    )
    return ModelEvaluation(
        slug=slug,
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision_attack=float(precision_score(y_true, y_pred, pos_label=ATTACK_LABEL)),
        recall_attack=float(recall_score(y_true, y_pred, pos_label=ATTACK_LABEL)),
        f1_attack=float(f1_score(y_true, y_pred, pos_label=ATTACK_LABEL)),
        precision_weighted=float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        recall_weighted=float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        f1_weighted=float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        confusion_matrix=cm.tolist(),
        classification_report=report,
        train_seconds=round(train_seconds, 3),
    )


def save_confusion_matrix_plot(evaluation: ModelEvaluation, output_path: Path) -> None:
    """Save a heatmap image of the BENIGN vs ATTACK confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_array = np.array(evaluation.confusion_matrix)
    sns.heatmap(
        cm_array,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(CLASS_NAMES),
        yticklabels=list(CLASS_NAMES),
        cbar=False,
        ax=ax,
    )
    ax.set_title(f"{evaluation.name} — Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_comparison_plot(
    evaluations: list[ModelEvaluation],
    output_path: Path,
) -> None:
    """Save a grouped bar chart comparing accuracy, precision, recall, and F1."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision_attack", "Precision (ATTACK)"),
        ("recall_attack", "Recall (ATTACK)"),
        ("f1_attack", "F1-Score (ATTACK)"),
    ]
    rows = []
    for ev in evaluations:
        ev_dict = asdict(ev)
        for key, label in metric_keys:
            rows.append({"Model": ev.name, "Metric": label, "Score": ev_dict[key]})

    df_plot = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(data=df_plot, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1.08)
    ax.set_title("Decision Tree vs Random Forest (NSL-KDD Test Set)")
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance_plot(
    pipeline: Pipeline,
    model_name: str,
    output_path: Path,
    top_n: int = 15,
) -> None:
    """Save a horizontal bar plot of the top N feature importances."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    top_idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(feature_names[top_idx], importances[top_idx], color="#2b6cb0")
    ax.set_title(f"{model_name} — Top {top_n} Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_reports(
    train_split: DatasetSplit,
    test_split: DatasetSplit,
    evaluations: list[ModelEvaluation],
    results_dir: Path,
) -> None:
    """Write CSV, JSON, and Markdown evaluation summaries into results/."""
    summary_rows = [
        {
            "model": ev.name,
            "accuracy": round(ev.accuracy, 4),
            "precision_attack": round(ev.precision_attack, 4),
            "recall_attack": round(ev.recall_attack, 4),
            "f1_attack": round(ev.f1_attack, 4),
            "precision_weighted": round(ev.precision_weighted, 4),
            "recall_weighted": round(ev.recall_weighted, 4),
            "f1_weighted": round(ev.f1_weighted, 4),
            "tn_benign": ev.confusion_matrix[0][0],
            "fp_benign_as_attack": ev.confusion_matrix[0][1],
            "fn_attack_as_benign": ev.confusion_matrix[1][0],
            "tp_attack": ev.confusion_matrix[1][1],
            "train_seconds": ev.train_seconds,
        }
        for ev in evaluations
    ]
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "metrics_summary.csv", index=False
    )

    payload = {
        "dataset": {
            "train": {
                "raw_rows": train_split.raw_rows,
                "clean_rows": train_split.clean_rows,
                "benign": train_split.benign_count,
                "attack": train_split.attack_count,
            },
            "test": {
                "raw_rows": test_split.raw_rows,
                "clean_rows": test_split.clean_rows,
                "benign": test_split.benign_count,
                "attack": test_split.attack_count,
            },
        },
        "models": [asdict(ev) for ev in evaluations],
    }
    (results_dir / "metrics_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Network Intrusion Detection — Evaluation Report",
        "",
        "## Dataset Summary (NSL-KDD: `BENIGN` vs `ATTACK`)",
        "",
        "| Split | Raw Rows | Clean Rows | BENIGN | ATTACK |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| Train (`KDDTrain+.txt`) | {train_split.raw_rows:,} | "
            f"{train_split.clean_rows:,} | {train_split.benign_count:,} | "
            f"{train_split.attack_count:,} |"
        ),
        (
            f"| Test (`KDDTest+.txt`) | {test_split.raw_rows:,} | "
            f"{test_split.clean_rows:,} | {test_split.benign_count:,} | "
            f"{test_split.attack_count:,} |"
        ),
        "",
        "## Model Comparison (Positive Class: `ATTACK`)",
        "",
        "| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ev in evaluations:
        md_lines.append(
            f"| {ev.name} | {ev.accuracy:.4f} | {ev.precision_attack:.4f} | "
            f"{ev.recall_attack:.4f} | {ev.f1_attack:.4f} | {ev.train_seconds:.3f} |"
        )

    for ev in evaluations:
        tn, fp = ev.confusion_matrix[0]
        fn, tp = ev.confusion_matrix[1]
        md_lines.extend(
            [
                "",
                f"## {ev.name}",
                "",
                "Confusion matrix (`rows = actual`, `cols = predicted`):",
                "",
                f"| Actual \\ Predicted | {BENIGN_LABEL} | {ATTACK_LABEL} |",
                "| --- | ---: | ---: |",
                f"| {BENIGN_LABEL} | {tn:,} | {fp:,} |",
                f"| {ATTACK_LABEL} | {fn:,} | {tp:,} |",
                "",
                "```text",
                ev.classification_report.strip(),
                "```",
            ]
        )

    (results_dir / "evaluation_report.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )


def save_confusion_matrix_plot_multiclass(
    cm, labels: list[str], output_path: Path, title: str = "Random Forest — Multi-Class Confusion Matrix"
) -> None:
    """Save a heatmap image of a multi-class confusion matrix."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance_plot_multiclass(
    pipeline: Pipeline,
    feature_names: list[str],
    output_path: Path,
    top_n: int = 15,
    title: str = "Random Forest — Top Feature Importances (Multi-Class)",
) -> None:
    """Save a horizontal bar plot of the top N feature importances for a multiclass pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    out_feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    top_idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(out_feature_names[top_idx], importances[top_idx], color="#2b6cb0")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_multiclass_metrics_json(
    metrics_payload: dict,
    output_path: Path,
) -> None:
    """Write the full multi-class evaluation payload to JSON."""
    output_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")


def save_multiclass_report_md(
    train_split,
    test_split,
    metrics_payload: dict,
    output_path: Path,
) -> None:
    """Write a Markdown evaluation report for the multi-class model."""
    labels = metrics_payload["labels"]
    m = metrics_payload["metrics"]
    per_class = metrics_payload["per_class"]
    cm = metrics_payload["confusion_matrix"]

    lines = [
        "# Network Intrusion Detection — Multi-Class Attack Classification Report",
        "",
        "## Dataset Summary (NSL-KDD 5-Class: Normal, DoS, Probe, R2L, U2R)",
        "",
        "| Split | Raw Rows | Clean Rows |",
        "| --- | ---: | ---: |",
        f"| Train (`KDDTrain+.txt`) | {train_split.raw_rows:,} | {train_split.clean_rows:,} |",
        f"| Test (`KDDTest+.txt`) | {test_split.raw_rows:,} | {test_split.clean_rows:,} |",
        "",
        "### Train class distribution",
        "",
        "| Class | Count |",
        "| --- | ---: |",
    ]
    for cat in labels:
        lines.append(f"| {cat} | {train_split.class_counts[cat]:,} |")
    lines.extend(
        [
            "",
            "### Test class distribution",
            "",
            "| Class | Count |",
            "| --- | ---: |",
        ]
    )
    for cat in labels:
        lines.append(f"| {cat} | {test_split.class_counts[cat]:,} |")
    lines.extend(
        [
            "",
            "## Overall Metrics",
            "",
            f"- Accuracy: {m['accuracy']:.4f}",
            f"- Precision (macro): {m['precision_macro']:.4f}",
            f"- Recall (macro): {m['recall_macro']:.4f}",
            f"- F1 (macro): {m['f1_macro']:.4f}",
            f"- Precision (weighted): {m['precision_weighted']:.4f}",
            f"- Recall (weighted): {m['recall_weighted']:.4f}",
            f"- F1 (weighted): {m['f1_weighted']:.4f}",
            f"- Train time: {metrics_payload['model']['train_seconds']:.3f}s",
            "",
            "## Per-Class Metrics",
            "",
            "| Class | Precision | Recall | F1 | Support | Intrusion | Recommended Control |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    from src.config import is_intrusion, control_for

    for cat in labels:
        pc = per_class[cat]
        lines.append(
            f"| {cat} | {pc['precision']:.4f} | {pc['recall']:.4f} | {pc['f1']:.4f} | "
            f"{pc['support']:,} | {'Yes' if is_intrusion(cat) else 'No'} | {control_for(cat)} |"
        )
    lines.extend(
        [
            "",
            "## Classification Report",
            "",
            "```text",
            metrics_payload["classification_report"],
            "```",
            "",
            "## Artifacts",
            "",
            "- `multiclass_rf_model.joblib` — trained pipeline (preprocessor + Random Forest)",
            "- `multiclass_confusion_matrix.png` — confusion matrix heatmap",
            "- `multiclass_top_features.png` — top feature importances",
            "- `multiclass_metrics.json` — full metrics JSON",
            "- `multiclass_metrics.csv` — per-class metrics CSV",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
