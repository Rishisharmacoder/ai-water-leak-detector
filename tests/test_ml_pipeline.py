"""Focused tests for feature windows, alert levels, and controlled leak behavior."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))
sys.path.insert(0, str(APP_ROOT / "src"))

from feature_engineering import build_features
from live_detection import _alert


def _frame(flow_values: list[float], start: str = "2026-12-29T00:00:00Z") -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=len(flow_values), freq="s", tz="UTC")
    total = np.cumsum(np.asarray(flow_values) / 60.0)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "time_sec": np.arange(len(flow_values), dtype=float),
            "flow_rate": flow_values,
            "total_litres": total,
            "leak_status": 0,
            "source_file": "test",
            "session_label": "normal",
        }
    )


class FeatureEngineeringTests(unittest.TestCase):
    def test_normal_tap_usage_has_short_continuous_duration(self) -> None:
        flow = [0.0] * 5 + [5.0] * 5 + [0.0] * 5
        features = build_features(_frame(flow))
        self.assertLess(float(features.iloc[-1]["continuous_duration"]), 1.0)
        self.assertEqual(float(features.iloc[9]["continuous_duration"]), 4.0)

    def test_bucket_filling_has_30_second_continuous_duration(self) -> None:
        flow = [5.0] * 30
        features = build_features(_frame(flow))
        self.assertEqual(float(features.iloc[-1]["continuous_duration"]), 29.0)
        self.assertGreater(float(features.iloc[-1]["w30_mean_flow"]), 4.0)

    def test_long_duration_usage_has_10_minute_duration(self) -> None:
        flow = [0.1] * 600
        features = build_features(_frame(flow))
        self.assertGreaterEqual(float(features.iloc[-1]["continuous_duration"]), 599.0)
        self.assertGreater(float(features.iloc[-1]["w60_active_duration"]), 59.0)

    def test_controlled_leak_is_critical_at_300_seconds(self) -> None:
        flow = [0.1] * 301
        features = build_features(_frame(flow))
        duration = float(features.iloc[-1]["continuous_duration"])
        level, name, _ = _alert(True, 0, 0.1, duration)
        self.assertEqual(level, 4)
        self.assertEqual(name, "Critical Leak Alert")

    def test_window_features_exist_for_10_30_60_seconds(self) -> None:
        features = build_features(_frame([1.0] * 61))
        for window in [10, 30, 60]:
            self.assertIn(f"w{window}_mean_flow", features.columns)
            self.assertIn(f"w{window}_std_flow", features.columns)
            self.assertIn(f"w{window}_total_water", features.columns)


class AlertLevelTests(unittest.TestCase):
    def test_normal_usage_is_level_one(self) -> None:
        level, name, _ = _alert(False, 0, 0.0, 0.0)
        self.assertEqual(level, 1)
        self.assertEqual(name, "Normal Usage")

    def test_ml_anomaly_is_level_two(self) -> None:
        level, name, _ = _alert(True, 0, 1.0, 5.0)
        self.assertEqual(level, 2)
        self.assertEqual(name, "Suspicious Water Usage")

    def test_sustained_anomaly_is_level_three(self) -> None:
        level, name, _ = _alert(True, 0, 1.0, 30.0)
        self.assertEqual(level, 3)
        self.assertEqual(name, "Possible Continuous Leak")


if __name__ == "__main__":
    unittest.main()
