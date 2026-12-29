"""Live ESP32 serial detection with ML anomaly scoring and alert levels."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import serial


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS
from feature_engineering import build_features


LOG_COLUMNS = [
    "timestamp",
    "time_sec",
    "flow_rate",
    "total_litres",
    "rule_status",
    "ml_prediction",
    "ml_score",
    "continuous_duration",
    "alert_level",
    "alert_name",
    "message",
]


def _number(value: str) -> Optional[float]:
    try:
        number = float(value.strip())
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _parse_row(line: str) -> Optional[tuple[Optional[float], ...]]:
    values = next(csv.reader([line.strip()]), [])
    if not values:
        return None
    if values[0].strip().lstrip("\ufeff").lower() == "time_sec":
        return None
    if len(values) < 4:
        values += [""] * (4 - len(values))
    return tuple(_number(value) for value in values[:4])


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _alert(
    ml_anomaly: bool,
    rule_status: float,
    flow: float,
    duration: float,
) -> tuple[int, str, str]:
    rule_alert = rule_status > 0
    active = flow > 0.05
    if (ml_anomaly or rule_alert) and duration >= 300:
        return (
            4,
            "Critical Leak Alert",
            "Sustained suspicious flow has continued for 5 minutes.",
        )
    if (ml_anomaly or rule_alert) and duration >= 30:
        return (
            3,
            "Possible Continuous Leak",
            "ML or rule-based suspicion is sustained for 30 seconds.",
        )
    if active and duration >= 600:
        return (
            4,
            "Critical Leak Alert",
            "Continuous water flow has lasted 10 minutes.",
        )
    if active and duration >= 60:
        return (
            3,
            "Possible Continuous Leak",
            "Continuous water flow has lasted 1 minute.",
        )
    if ml_anomaly or rule_alert:
        return (
            2,
            "Suspicious Water Usage",
            "ML anomaly or existing ESP32 rule status requires review.",
        )
    return (1, "Normal Usage", "No ML anomaly or rule alert.")


def _should_log(
    level: int,
    now: float,
    last_level: int,
    last_time: float,
) -> bool:
    if level <= 1:
        return False
    cooldown = {2: 300.0, 3: 600.0, 4: 900.0}.get(level, 300.0)
    if level > last_level:
        return True
    if level != last_level:
        return True
    return now - last_time >= cooldown


def _intelligent_state(
    ml_anomaly: bool,
    rule_status: float,
    flow: float,
    duration: float,
    previous_flow: float,
    high_flow_duration: float,
) -> tuple[str, int, str]:
    rule_alert = rule_status > 0
    sudden_jump = flow - previous_flow >= 15.0
    high_flow = flow >= 25.0
    slow_flow = 0.05 < flow <= 1.0

    if slow_flow and ml_anomaly and duration >= 600:
        return "CRITICAL", 4, "Slow flow persisted 10 minutes with ML anomaly."
    if rule_alert and duration >= 600:
        return "CRITICAL", 4, "ESP32 rule alert persisted 10 minutes."
    if high_flow and ml_anomaly and high_flow_duration >= 300:
        return "CRITICAL", 4, "High flow persisted 5 minutes with ML anomaly."

    if slow_flow and ml_anomaly and duration >= 300:
        return "LEAK_DETECTED", 3, "Slow flow persisted 5 minutes with ML anomaly."
    if rule_alert and duration >= 300:
        return "LEAK_DETECTED", 3, "ESP32 rule alert persisted 5 minutes."
    if high_flow and ml_anomaly and high_flow_duration >= 120:
        return "LEAK_DETECTED", 3, "High flow persisted 2 minutes with ML anomaly."

    if ml_anomaly and sudden_jump and high_flow:
        return "WARNING", 2, "Sudden unusually high flow may be a burst."
    if ml_anomaly and high_flow_duration >= 10:
        return "WARNING", 2, "High flow persisted 10 seconds with ML anomaly."
    if ml_anomaly or rule_alert:
        return "WARNING", 2, "ML anomaly or ESP32 rule status requires review."
    return "NORMAL", 1, "No sustained ML anomaly or rule alert."


def _hysteresis(
    requested_state: str,
    confirmed_state: str,
    pending_state: str,
    pending_count: int,
) -> tuple[str, str, int]:
    required = 3 if requested_state == "NORMAL" else 2
    if requested_state == confirmed_state:
        return confirmed_state, requested_state, 0
    if requested_state == pending_state:
        pending_count += 1
    else:
        pending_state = requested_state
        pending_count = 1
    if pending_count >= required:
        return requested_state, requested_state, 0
    return confirmed_state, pending_state, pending_count


def _send_command(
    connection: serial.Serial,
    command: str,
    state: str = "",
    level: int = 0,
    reason: str = "",
    ml_prediction: int = 1,
    ml_score: float = 0.0,
) -> None:
    if command == "HEARTBEAT":
        payload = "HEARTBEAT\n"
    else:
        safe_reason = reason.replace(",", " ").replace("\n", " ").replace("\r", " ")
        payload = (
            f"ALERT,{state},{level},{ml_prediction},{ml_score:.6f},"
            f"{safe_reason}\n"
        )
    connection.write(payload.encode("utf-8"))
    connection.flush()


def run(
    port: str,
    baud_rate: int,
    timeout: float,
    reconnect_seconds: float,
    model_path: Path,
    log_path: Path,
    warmup_seconds: int,
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact missing: {model_path}. Train the model first."
        )
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_names = artifact["feature_names"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(log_file)
    if log_path.stat().st_size == 0:
        writer.writerow(LOG_COLUMNS)

    readings: deque[dict[str, object]] = deque(maxlen=3600)
    connection: Optional[serial.Serial] = None
    last_level = 1
    last_alert_time = 0.0
    warmup_start = time.monotonic()
    last_feature_mono = warmup_start
    last_heartbeat = 0.0
    last_command = 0.0
    last_command_state = "NORMAL"
    confirmed_state = "NORMAL"
    pending_state = "NORMAL"
    pending_count = 0
    previous_flow = 0.0
    high_flow_duration = 0.0
    logging.info("Live detection started on %s", port)

    try:
        while True:
            if connection is None or not connection.is_open:
                try:
                    connection = serial.Serial(
                        port=port,
                        baudrate=baud_rate,
                        timeout=timeout,
                    )
                    logging.info("Serial connection opened")
                except serial.SerialException as exc:
                    logging.error("Cannot open %s: %s", port, exc)
                    time.sleep(reconnect_seconds)
                    continue

            try:
                line = connection.readline().decode(
                    "utf-8", errors="replace"
                ).strip()
            except (serial.SerialException, OSError) as exc:
                logging.error("Serial read failed: %s", exc)
                connection.close()
                connection = None
                time.sleep(reconnect_seconds)
                continue

            now_mono = time.monotonic()
            if connection and connection.is_open and now_mono - last_heartbeat >= 5:
                _send_command(connection, "HEARTBEAT")
                last_heartbeat = now_mono

            if not line:
                continue
            row = _parse_row(line)
            if row is None:
                continue
            time_sec, flow, total, rule_status = row
            if flow is None or total is None:
                logging.warning("Invalid flow/total reading ignored")
                continue
            if flow < 0 or total < 0:
                logging.warning("Negative flow/total reading ignored")
                continue

            now_utc = pd.Timestamp.now(tz="UTC")
            readings.append(
                {
                    "timestamp": now_utc,
                    "time_sec": time_sec,
                    "flow_rate": flow,
                    "total_litres": total,
                    "leak_status": rule_status,
                    "source_file": "live",
                    "session_label": "unknown",
                }
            )

            warmup_elapsed = time.monotonic() - warmup_start
            if warmup_elapsed < warmup_seconds:
                last_feature_mono = now_mono
                print(
                    f"{_utc_now()} warmup {warmup_elapsed:.1f}/{warmup_seconds}s "
                    f"flow={flow:.2f}"
                )
                continue

            live_frame = pd.DataFrame(readings)
            features = build_features(live_frame)
            if features.empty:
                continue
            current = features.iloc[-1]
            feature_row = pd.DataFrame([current[feature_names]])
            prediction = int(model.predict(feature_row)[0])
            ml_anomaly = prediction == -1
            ml_score = float(model.decision_function(feature_row)[0])
            duration = float(current["continuous_duration"])
            feature_mono = time.monotonic()
            dt = max(0.0, feature_mono - last_feature_mono)
            last_feature_mono = feature_mono
            if flow >= 25.0:
                high_flow_duration += dt
            else:
                high_flow_duration = 0.0
            requested_state, requested_level, reason = _intelligent_state(
                ml_anomaly,
                float(rule_status or 0),
                flow,
                duration,
                previous_flow,
                high_flow_duration,
            )
            confirmed_state, pending_state, pending_count = _hysteresis(
                requested_state,
                confirmed_state,
                pending_state,
                pending_count,
            )
            level = {
                "NORMAL": 1,
                "WARNING": 2,
                "LEAK_DETECTED": 3,
                "CRITICAL": 4,
            }[confirmed_state]
            alert_name = {
                "NORMAL": "Normal Usage",
                "WARNING": "Suspicious Water Usage",
                "LEAK_DETECTED": "Possible Continuous Leak",
                "CRITICAL": "Critical Leak Alert",
            }[confirmed_state]
            message = reason
            command_due = (
                confirmed_state != last_command_state
                or feature_mono - last_command >= 30.0
            )
            if command_due:
                _send_command(
                    connection,
                    "ALERT",
                    confirmed_state,
                    level,
                    reason,
                    prediction,
                    ml_score,
                )
                last_command = feature_mono
                last_command_state = confirmed_state
            previous_flow = flow
            should_log_alert = _should_log(
                level, feature_mono, last_level, last_alert_time
            )
            if level == 1 or should_log_alert:
                writer.writerow(
                    [
                        _utc_now(),
                        time_sec,
                        flow,
                        total,
                        rule_status,
                        prediction,
                        ml_score,
                        duration,
                        level,
                        alert_name,
                        message,
                    ]
                )
                log_file.flush()
                if level > 1:
                    last_level = level
                    last_alert_time = feature_mono

            print(
                f"{_utc_now()} flow={flow:.2f} ml={'ANOMALY' if ml_anomaly else 'NORMAL'} "
                f"score={ml_score:.4f} rule={rule_status} "
                f"duration={duration:.1f}s level={level} {alert_name}"
            )
    except KeyboardInterrupt:
        logging.info("Live detection stopped by user")
    finally:
        if connection and connection.is_open:
            connection.close()
        log_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=SETTINGS.com_port)
    parser.add_argument("--baud", type=int, default=SETTINGS.baud_rate)
    parser.add_argument("--timeout", type=float, default=SETTINGS.serial_timeout)
    parser.add_argument(
        "--reconnect",
        type=float,
        default=SETTINGS.serial_reconnect_seconds,
    )
    parser.add_argument("--model", type=Path, default=SETTINGS.model_path)
    parser.add_argument("--log", type=Path, default=SETTINGS.live_log_path)
    parser.add_argument("--warmup-seconds", type=int, default=60)
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, SETTINGS.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    run(
        port=args.port,
        baud_rate=args.baud,
        timeout=args.timeout,
        reconnect_seconds=args.reconnect,
        model_path=args.model,
        log_path=args.log,
        warmup_seconds=args.warmup_seconds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
