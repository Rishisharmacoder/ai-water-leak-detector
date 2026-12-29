"""Evaluate a trained model with verified labels or clearly marked pseudo labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS


def _labels(frame: pd.DataFrame) -> tuple[np.ndarray, str]:
    for column in ["ground_truth", "is_leak"]:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().any():
                return values.fillna(0).astype(int).to_numpy(), column
    pseudo = (frame.get("session_label", "unknown").astype(str) == "suspected").astype(
        int
    )
    return pseudo.to_numpy(), "pseudo_session_label_suspected"


def evaluate(input_path: Path, model_path: Path, output_path: Path) -> None:
    frame = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)
    artifact = joblib.load(model_path)
    names = artifact["feature_names"]
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame[names] = frame[names].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=names + ["timestamp"]).sort_values(
        "timestamp"
    ).reset_index(drop=True)
    y_true, label_source = _labels(frame)
    prediction = artifact["model"].predict(frame[names])
    y_pred = np.where(prediction == -1, 1, 0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    false_positive_rate = fp / (fp + tn) if (fp + tn) else 0.0
    detection_delay = None
    if label_source in {"ground_truth", "is_leak"}:
        leak_starts = frame.loc[y_true == 1, "timestamp"]
        anomaly_times = frame.loc[y_pred == 1, "timestamp"]
        if not leak_starts.empty and not anomaly_times.empty:
            first_leak = leak_starts.iloc[0]
            after = anomaly_times[anomaly_times >= first_leak]
            if not after.empty:
                detection_delay = float(
                    (after.iloc[0] - first_leak).total_seconds()
                )

    result = {
        "label_source": label_source,
        "real_labels": label_source in {"ground_truth", "is_leak"},
        "rows": len(frame),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(false_positive_rate),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "detection_delay_seconds": detection_delay,
        "warning": (
            None
            if label_source in {"ground_truth", "is_leak"}
            else "Pseudo labels used; metrics are not real leak accuracy."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(SETTINGS.processed_data_dir / "features.csv"),
    )
    parser.add_argument("--model", type=Path, default=SETTINGS.model_path)
    parser.add_argument(
        "--output",
        type=Path,
        default=SETTINGS.models_dir / "evaluation.json",
    )
    args = parser.parse_args()
    evaluate(Path(args.input), args.model, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
