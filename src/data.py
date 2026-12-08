"""Data loading, cleaning, binary label mapping, and feature preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.config import (
    ALL_RAW_COLUMNS,
    ATTACK_LABEL,
    BENIGN_LABEL,
    CATEGORICAL_COLUMNS,
    DIFFICULTY_COLUMN,
    FEATURE_COLUMNS,
    MULTICLASS_LABELS,
    NUMERIC_COLUMNS,
    RAW_LABEL_COLUMN,
    TEST_FILENAME,
    TRAIN_FILENAME,
    map_raw_label_to_category,
)


@dataclass(frozen=True)
class DatasetSplit:
    """Cleaned features, binary targets, and cleaning summary for one split."""

    features: pd.DataFrame
    target: pd.Series
    raw_rows: int
    clean_rows: int
    benign_count: int
    attack_count: int


def resolve_dataset_paths(dataset_dir: Path) -> tuple[Path, Path]:
    """Locate NSL-KDD train and test files under dataset/ or dataset/nslkdd/."""
    candidate_dirs = (dataset_dir / "nslkdd", dataset_dir)
    for base in candidate_dirs:
        train_path = base / TRAIN_FILENAME
        test_path = base / TEST_FILENAME
        if train_path.is_file() and test_path.is_file():
            return train_path, test_path

    raise FileNotFoundError(
        f"Could not find {TRAIN_FILENAME} and {TEST_FILENAME} in "
        f"{dataset_dir / 'nslkdd'} or {dataset_dir}."
    )


def map_binary_label(raw_label: str) -> str:
    """Map NSL-KDD raw traffic label to BENIGN ('normal') or ATTACK."""
    return BENIGN_LABEL if str(raw_label).strip().lower() == "normal" else ATTACK_LABEL


def load_and_clean_split(csv_path: Path) -> DatasetSplit:
    """Load an NSL-KDD .txt/.csv file, clean invalid rows, and map binary labels."""
    df = pd.read_csv(csv_path, header=None, names=ALL_RAW_COLUMNS)
    raw_rows = len(df)

    # Drop the trailing difficulty score column so benchmark metadata cannot leak into features.
    df = df.drop(columns=[DIFFICULTY_COLUMN])

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    df[RAW_LABEL_COLUMN] = df[RAW_LABEL_COLUMN].astype(str).str.strip()
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    target = df[RAW_LABEL_COLUMN].map(map_binary_label)
    features = df.loc[:, list(FEATURE_COLUMNS)].copy()

    benign_count = int((target == BENIGN_LABEL).sum())
    attack_count = int((target == ATTACK_LABEL).sum())

    return DatasetSplit(
        features=features,
        target=target,
        raw_rows=raw_rows,
        clean_rows=len(df),
        benign_count=benign_count,
        attack_count=attack_count,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer encoding categoricals while passing numeric features through."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_COLUMNS),
            ),
            ("numeric", "passthrough", list(NUMERIC_COLUMNS)),
        ],
        verbose_feature_names_out=False,
    )


@dataclass(frozen=True)
class MultiClassSplit:
    """Cleaned features, multi-class targets, and class distribution for one split."""

    features: pd.DataFrame
    target: pd.Series
    category_names: tuple[str, ...]
    raw_rows: int
    clean_rows: int
    class_counts: dict[str, int]


def load_and_clean_split_multiclass(csv_path: Path) -> MultiClassSplit:
    """Load an NSL-KDD file, clean it, and map raw labels to 5 attack categories."""
    df = pd.read_csv(csv_path, header=None, names=ALL_RAW_COLUMNS)
    raw_rows = len(df)

    # Drop the trailing difficulty score column so benchmark metadata cannot leak into features.
    df = df.drop(columns=[DIFFICULTY_COLUMN])

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).str.strip()
    df[RAW_LABEL_COLUMN] = df[RAW_LABEL_COLUMN].astype(str).str.strip().str.lower()
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    target_categories = df[RAW_LABEL_COLUMN].map(map_raw_label_to_category)
    features = df.loc[:, list(FEATURE_COLUMNS)].copy()

    class_counts = {cat: int((target_categories == cat).sum()) for cat in MULTICLASS_LABELS}

    return MultiClassSplit(
        features=features,
        target=target_categories,
        category_names=MULTICLASS_LABELS,
        raw_rows=raw_rows,
        clean_rows=len(df),
        class_counts=class_counts,
    )
