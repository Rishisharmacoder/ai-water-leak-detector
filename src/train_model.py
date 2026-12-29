"""Train Isolation Forest and compare candidate anomaly detectors."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS
from feature_engineering import feature_names


def _labels(frame: pd.DataFrame) -> tuple[np.ndarray, str]:
    if "ground_truth" in frame.columns:
        values = pd.to_numeric(frame["ground_truth"], errors="coerce")
        if values.notna().any():
            return values.fillna(0).astype(int).to_numpy(), "ground_truth"
    if "is_leak" in frame.columns:
        values = pd.to_numeric(frame["is_leak"], errors="coerce")
        if values.notna().any():
            return values.fillna(0).astype(int).to_numpy(), "is_leak"
    pseudo = (frame.get("session_label", "unknown").astype(str) == "suspected").astype(
        int
    )
    return pseudo.to_numpy(), "pseudo_session_label_suspected"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(
            np.mean((y_pred[y_true == 0] == 1)) if np.any(y_true == 0) else 0.0
        ),
    }


def _candidate_pipeline(name: str, contamination: float) -> Pipeline:
    if name == "isolation_forest":
        estimator = IsolationForest(
            n_estimators=300,
            contamination=contamination,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        )
    elif name == "lof":
        estimator = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=True,
            n_jobs=-1,
        )
    elif name == "one_class_svm":
        estimator = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=contamination,
        )
    else:
        raise ValueError(f"Unknown candidate: {name}")
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def _predict(pipeline: Pipeline, data: pd.DataFrame) -> np.ndarray:
    prediction = pipeline.predict(data)
    return np.where(prediction == -1, 1, 0)


def train(
    input_path: Path,
    model_path: Path,
    config_path: Path,
    summary_path: Path,
    contamination: float,
    train_fraction: float,
    compare: bool,
) -> None:
    frame = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(
        drop=True
    )
    names = feature_names()
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    frame[names] = frame[names].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna(subset=names)
    if len(frame) < 100:
        raise ValueError("At least 100 complete feature rows are required")

    split_index = int(len(frame) * train_fraction)
    train_frame = frame.iloc[:split_index].copy()
    test_frame = frame.iloc[split_index:].copy()
    normal_train = train_frame[
        train_frame.get("session_label", "unknown").astype(str) == "normal"
    ]
    if len(normal_train) < 50:
        raise ValueError(
            "Fewer than 50 normal-labelled rows exist before the chronological "
            "split. Collect verified normal household data and label it normal."
        )

    X_train = normal_train[names]
    X_test = test_frame[names]
    y_test, label_source = _labels(test_frame)
    is_real_labels = label_source in {"ground_truth", "is_leak"}
    if not is_real_labels:
        print(
            "WARNING: evaluation labels are pseudo labels from "
            "session_label == suspected. Metrics are not real leak accuracy."
        )

    selected = _candidate_pipeline("isolation_forest", contamination)
    selected.fit(X_train)
    selected_prediction = _predict(selected, X_test)
    selected_metrics = _metrics(y_test, selected_prediction)

    artifact = {
        "model": selected,
        "model_name": "isolation_forest",
        "feature_names": names,
        "contamination": contamination,
        "threshold": 0.0,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_start": train_frame["timestamp"].iloc[0].isoformat(),
        "train_end": train_frame["timestamp"].iloc[-1].isoformat(),
        "test_start": test_frame["timestamp"].iloc[0].isoformat(),
        "test_end": test_frame["timestamp"].iloc[-1].isoformat(),
        "label_source": label_source,
        "real_labels": is_real_labels,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)

    config = {
        "feature_names": names,
        "windows_seconds": [10, 30, 60],
        "flow_active_threshold_lpm": 0.05,
        "model_name": "isolation_forest",
        "contamination": contamination,
        "threshold": 0.0,
        "normal_training_only": True,
        "chronological_split": True,
        "train_fraction": train_fraction,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    summary = {
        "selected": {
            "model": "isolation_forest",
            "metrics": selected_metrics,
            "label_source": label_source,
            "real_labels": is_real_labels,
        },
        "candidates": {},
        "warning": (
            None
            if is_real_labels
            else "Pseudo labels used; metrics are not real leak accuracy."
        ),
    }

    if compare:
        for name in ["lof", "one_class_svm"]:
            candidate = _candidate_pipeline(name, contamination)
            candidate.fit(X_train)
            prediction = _predict(candidate, X_test)
            summary["candidates"][name] = {
                "metrics": _metrics(y_test, prediction),
                "label_source": label_source,
            }

    if "ground_truth" in frame.columns or "is_leak" in frame.columns:
        labels, label_source_rf = _labels(train_frame)
        if label_source_rf in {"ground_truth", "is_leak"}:
            train_y = labels
            rf = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
            rf.fit(train_frame[names], train_y)
            rf_prediction = rf.predict(test_frame[names])
            summary["candidates"]["random_forest"] = {
                "metrics": _metrics(y_test, rf_prediction),
                "label_source": label_source_rf,
                "requires_verified_labels": True,
            }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved model: {model_path}")
    print(f"Saved feature config: {config_path}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(SETTINGS.processed_data_dir / "features.csv"),
    )
    parser.add_argument("--model", type=Path, default=SETTINGS.model_path)
    parser.add_argument(
        "--feature-config", type=Path, default=SETTINGS.feature_config_path
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=SETTINGS.models_dir / "training_summary.json",
    )
    parser.add_argument("--contamination", type=float, default=0.03)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if not 0 < args.contamination < 0.5:
        raise ValueError("contamination must be between 0 and 0.5")
    if not 0.5 <= args.train_fraction < 1:
        raise ValueError("train-fraction must be between 0.5 and 1")
    train(
        input_path=Path(args.input),
        model_path=args.model,
        config_path=args.feature_config,
        summary_path=args.summary,
        contamination=args.contamination,
        train_fraction=args.train_fraction,
        compare=args.compare,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
