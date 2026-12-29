"""Clean raw ESP32 CSV files and create a chronological processed dataset."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path
from typing import Optional

import pandas as pd


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS


REQUIRED_COLUMNS = {"time_sec", "flow_rate", "total_litres", "leak_status"}
NUMERIC_COLUMNS = ["time_sec", "flow_rate", "total_litres", "leak_status"]


def _parse_reference_time(value: Optional[str]) -> Optional[pd.Timestamp]:
    if not value:
        return None
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        raise ValueError(f"Invalid reference timestamp: {value}")
    return timestamp


def load_csv_files(pattern: str) -> pd.DataFrame:
    paths = sorted(Path(path) for path in glob.glob(pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(f"No CSV files matched: {pattern}")

    frames = []
    for path in paths:
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        frame["source_file"] = path.name
        frame["session_label"] = frame.get("session_label", "unknown")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def clean_readings(
    data: pd.DataFrame,
    reference_time: Optional[pd.Timestamp] = None,
    source_label: Optional[str] = None,
) -> pd.DataFrame:
    frame = data.copy()
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame.loc[frame["time_sec"] < 0, "time_sec"] = pd.NA
    frame.loc[frame["flow_rate"] < 0, "flow_rate"] = pd.NA
    frame.loc[frame["total_litres"] < 0, "total_litres"] = pd.NA
    frame.loc[frame["leak_status"] < 0, "leak_status"] = pd.NA

    if source_label:
        if source_label not in {"normal", "suspected", "unknown"}:
            raise ValueError("source_label must be normal, suspected, or unknown")
        frame["session_label"] = source_label
    frame["session_label"] = frame["session_label"].fillna("unknown").astype(str)

    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, errors="coerce"
        )
    else:
        frame["timestamp"] = pd.NaT

    missing_timestamp = frame["timestamp"].isna()
    if missing_timestamp.any():
        if reference_time is None:
            raise ValueError(
                "timestamp is missing. Pass --reference-time."
            )
        missing_time_sec = frame.loc[missing_timestamp, "time_sec"].isna()
        if missing_time_sec.any():
            raise ValueError(
                "Cannot derive timestamp because time_sec is missing on some rows."
            )
        frame.loc[missing_timestamp, "timestamp"] = (
            reference_time
            + pd.to_timedelta(frame.loc[missing_timestamp, "time_sec"], unit="s")
        )

    frame["source_file"] = frame["source_file"].fillna("unknown").astype(str)
    frame = frame.sort_values(["timestamp", "source_file"]).reset_index(drop=True)
    frame = frame.drop_duplicates(subset=["timestamp"], keep="last")

    for column in ["flow_rate", "total_litres", "time_sec"]:
        frame[column] = frame.groupby("source_file", sort=False)[column].transform(
            lambda values: values.interpolate(
                method="linear", limit=3, limit_direction="both"
            )
        )

    frame = frame.dropna(subset=["timestamp", "flow_rate", "total_litres"])
    frame = frame.sort_values("timestamp").reset_index(drop=True)

    missing_time = frame["time_sec"].isna()
    if missing_time.any():
        first_timestamp = frame["timestamp"].iloc[0]
        frame.loc[missing_time, "time_sec"] = (
            frame.loc[missing_time, "timestamp"] - first_timestamp
        ).dt.total_seconds()

    frame["timestamp"] = frame["timestamp"].dt.strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(SETTINGS.raw_data_dir / "**" / "*.csv"),
        help="CSV glob. Use quotes around patterns containing *.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--reference-time",
        default=SETTINGS.data_reference_timestamp,
        help="UTC timestamp used when old CSV files have no timestamp column.",
    )
    parser.add_argument(
        "--source-label",
        choices=["normal", "suspected", "unknown"],
        help="Override session_label for every row.",
    )
    args = parser.parse_args()

    reference_time = _parse_reference_time(args.reference_time)
    data = load_csv_files(args.input)
    cleaned = clean_readings(data, reference_time, args.source_label)

    output = args.output or (SETTINGS.processed_data_dir / "processed_readings.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False, encoding="utf-8")
    print(f"Processed {len(cleaned)} readings")
    print(f"Saved to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

