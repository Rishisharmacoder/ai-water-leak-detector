"""Merge verified 0/1 leak labels into feature rows for real evaluation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS


def merge_labels(features_path: Path, labels_path: Path, output_path: Path) -> None:
    features = pd.read_csv(features_path, encoding="utf-8-sig", low_memory=False)
    labels = pd.read_csv(labels_path, encoding="utf-8-sig", low_memory=False)
    if "timestamp" not in labels.columns:
        raise ValueError("Labels CSV must contain timestamp")
    label_columns = [
        column for column in ["ground_truth", "is_leak"] if column in labels.columns
    ]
    if not label_columns:
        raise ValueError("Labels CSV must contain ground_truth or is_leak")
    if len(label_columns) > 1:
        raise ValueError("Use only one label column: ground_truth or is_leak")

    label_column = label_columns[0]
    labels["timestamp"] = pd.to_datetime(
        labels["timestamp"], utc=True, errors="coerce"
    )
    labels[label_column] = pd.to_numeric(
        labels[label_column], errors="coerce"
    )
    if labels["timestamp"].isna().any():
        raise ValueError("Labels CSV contains invalid timestamps")
    if labels[label_column].isna().any():
        raise ValueError("Labels CSV contains invalid label values")
    if not labels[label_column].isin([0, 1]).all():
        raise ValueError("Label values must be 0 (normal) or 1 (leak)")
    if labels["timestamp"].duplicated().any():
        raise ValueError("Labels CSV contains duplicate timestamps")

    features["timestamp"] = pd.to_datetime(
        features["timestamp"], utc=True, errors="coerce"
    )
    merged = features.merge(
        labels[["timestamp", label_column]],
        on="timestamp",
        how="left",
        validate="one_to_one",
    )
    if merged[label_column].isna().all():
        raise ValueError("No timestamps matched between features and labels")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Matched labels: {merged[label_column].notna().sum()} rows")
    print(f"Saved labeled features: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=SETTINGS.processed_data_dir / "features.csv",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=SETTINGS.test_data_dir / "labels_template.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SETTINGS.test_data_dir / "features_labeled.csv",
    )
    args = parser.parse_args()
    merge_labels(args.features, args.labels, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
