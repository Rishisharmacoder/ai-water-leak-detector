"""Create chronological rolling-window features for anomaly detection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS


WINDOWS = (10, 30, 60)
FLOW_ACTIVE_THRESHOLD = 0.05


def _window_features(
    frame: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    timestamp = frame["timestamp"]
    flow = frame["flow_rate"]
    total = frame["total_litres"]
    active = flow > FLOW_ACTIVE_THRESHOLD

    timestamp_index = pd.DatetimeIndex(timestamp.to_numpy())
    indexed = pd.DataFrame(
        {
            "timestamp": timestamp.to_numpy(),
            "flow_rate": flow.to_numpy(),
            "total_litres": total.to_numpy(),
            "active": active.astype(float).to_numpy(),
        },
        index=timestamp_index,
    )
    window = f"{window_seconds}s"
    roll = indexed[["flow_rate", "active"]].rolling(window, min_periods=1)
    prefix = f"w{window_seconds}"

    result = pd.DataFrame(index=frame.index)
    result[f"{prefix}_mean_flow"] = roll["flow_rate"].mean().to_numpy()
    result[f"{prefix}_max_flow"] = roll["flow_rate"].max().to_numpy()
    result[f"{prefix}_min_flow"] = roll["flow_rate"].min().to_numpy()
    result[f"{prefix}_std_flow"] = roll["flow_rate"].std(ddof=0).fillna(0).to_numpy()
    result[f"{prefix}_flow_variation"] = (
        (result[f"{prefix}_max_flow"] - result[f"{prefix}_min_flow"])
        / result[f"{prefix}_mean_flow"].replace(0, np.nan)
    ).fillna(0)
    result[f"{prefix}_active_duration"] = (
        roll["active"].sum() * 1.0
    ).to_numpy()
    result[f"{prefix}_usage_frequency"] = (
        roll["active"].mean().to_numpy()
    )
    result[f"{prefix}_total_water"] = (
        indexed["total_litres"].rolling(window, min_periods=1).max()
        - indexed["total_litres"].rolling(window, min_periods=1).min()
    ).to_numpy()
    return result


def _continuous_duration(frame: pd.DataFrame) -> pd.Series:
    active = frame["flow_rate"] > FLOW_ACTIVE_THRESHOLD
    timestamp = frame["timestamp"]
    duration = pd.Series(0.0, index=frame.index)
    current = 0.0
    previous_active_timestamp = None
    for position, (is_active, current_timestamp) in enumerate(
        zip(active.to_numpy(), timestamp.to_numpy())
    ):
        current_timestamp = pd.Timestamp(current_timestamp)
        if is_active:
            if previous_active_timestamp is None:
                current = 0.0
            else:
                gap = (
                    current_timestamp - previous_active_timestamp
                ).total_seconds()
                current += max(0.0, gap)
            duration.iloc[position] = current
            previous_active_timestamp = current_timestamp
        else:
            current = 0.0
            duration.iloc[position] = 0.0
            previous_active_timestamp = None
    return duration


def _time_since_last_usage(frame: pd.DataFrame) -> pd.Series:
    active = frame["flow_rate"] > FLOW_ACTIVE_THRESHOLD
    timestamp = frame["timestamp"]
    last_active = None
    output = pd.Series(np.nan, index=frame.index)
    for position, (is_active, current_timestamp) in enumerate(
        zip(active.to_numpy(), timestamp.to_numpy())
    ):
        current_timestamp = pd.Timestamp(current_timestamp)
        if is_active:
            last_active = current_timestamp
            output.iloc[position] = 0.0
        elif last_active is not None:
            output.iloc[position] = (
                current_timestamp - last_active
            ).total_seconds()
    return output.fillna(3600.0)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build features per source_file. Never roll across collection sessions."""
    required = {
        "timestamp",
        "flow_rate",
        "total_litres",
        "source_file",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = data.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["flow_rate"] = pd.to_numeric(frame["flow_rate"], errors="coerce")
    frame["total_litres"] = pd.to_numeric(frame["total_litres"], errors="coerce")
    frame["source_file"] = frame["source_file"].fillna("unknown").astype(str)
    frame = frame.dropna(subset=["timestamp", "flow_rate", "total_litres"])
    frame = frame.sort_values(["source_file", "timestamp"]).reset_index(drop=True)

    output_parts = []
    for source_file, group in frame.groupby("source_file", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        group["continuous_duration"] = _continuous_duration(group)
        group["time_since_last_usage"] = _time_since_last_usage(group)
        group["hour"] = group["timestamp"].dt.hour
        group["minute"] = group["timestamp"].dt.minute
        group["hour_sin"] = np.sin(2 * np.pi * group["hour"] / 24)
        group["hour_cos"] = np.cos(2 * np.pi * group["hour"] / 24)
        group["weekday"] = group["timestamp"].dt.day_of_week
        group["is_weekend"] = (group["weekday"] >= 5).astype(int)
        group["current_flow"] = group["flow_rate"]
        group["current_total_litres"] = group["total_litres"]
        for window in WINDOWS:
            group = pd.concat(
                [group, _window_features(group, window)],
                axis=1,
            )
        output_parts.append(group)

    if not output_parts:
        return pd.DataFrame()
    output = pd.concat(output_parts, ignore_index=True)
    output = output.sort_values("timestamp").reset_index(drop=True)
    return output


def feature_names() -> list[str]:
    names = [
        "current_flow",
        "continuous_duration",
        "time_since_last_usage",
        "hour_sin",
        "hour_cos",
        "weekday",
        "is_weekend",
    ]
    for window in WINDOWS:
        prefix = f"w{window}"
        names.extend(
            [
                f"{prefix}_mean_flow",
                f"{prefix}_max_flow",
                f"{prefix}_min_flow",
                f"{prefix}_std_flow",
                f"{prefix}_flow_variation",
                f"{prefix}_active_duration",
                f"{prefix}_usage_frequency",
                f"{prefix}_total_water",
            ]
        )
    return names


def save_feature_config(output: Path) -> None:
    config = {
        "feature_names": feature_names(),
        "windows_seconds": list(WINDOWS),
        "flow_active_threshold_lpm": FLOW_ACTIVE_THRESHOLD,
        "source": "feature_engineering.py",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(SETTINGS.processed_data_dir / "processed_readings.csv"),
    )
    parser.add_argument(
        "--output",
        default=str(SETTINGS.processed_data_dir / "features.csv"),
    )
    parser.add_argument(
        "--feature-config",
        default=str(SETTINGS.feature_config_path),
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    config_path = Path(args.feature_config)
    data = pd.read_csv(input_path, encoding="utf-8-sig", low_memory=False)
    features = build_features(data)
    if features.empty:
        raise ValueError("No usable feature rows")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, encoding="utf-8")
    save_feature_config(config_path)
    print(f"Created {len(features)} feature rows")
    print(f"Saved features: {output_path}")
    print(f"Saved feature config: {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
