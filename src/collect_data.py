"""Collect ESP32 CSV readings through USB serial and save raw CSV files."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import serial
from serial.tools import list_ports


APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import SETTINGS


RAW_COLUMNS = [
    "timestamp",
    "time_sec",
    "flow_rate",
    "total_litres",
    "leak_status",
    "source_file",
    "session_label",
]


def _parse_number(value: str) -> Optional[float]:
    try:
        text = value.strip()
        if not text:
            return None
        number = float(text)
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _parse_serial_row(line: str) -> Optional[tuple[Optional[float], ...]]:
    values = next(csv.reader([line.strip()]), [])
    if not values:
        return None
    first = values[0].strip().lstrip("\ufeff").lower()
    if first == "time_sec":
        return None
    if len(values) < 4:
        values += [""] * (4 - len(values))
    return tuple(_parse_number(value) for value in values[:4])


def _timestamp_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _format_number(value: Optional[float], decimals: Optional[int] = None) -> str:
    if value is None:
        return ""
    if decimals is None:
        return f"{value:g}"
    return f"{value:.{decimals}f}"


def _list_ports() -> None:
    ports = list(list_ports.comports())
    if not ports:
        print("No USB serial ports were detected.")
        return
    print("Detected serial ports:")
    for port in ports:
        description = port.description or "No description"
        print(f"  {port.device}: {description}")


def _open_serial(port: str, baud_rate: int, timeout: float) -> serial.Serial:
    return serial.Serial(port=port, baudrate=baud_rate, timeout=timeout)


def _write_row(
    writer: csv.writer,
    row: tuple[Optional[float], ...],
    source_file: str,
    session_label: str,
) -> None:
    time_sec, flow_rate, total_litres, leak_status = row
    writer.writerow(
        [
            _timestamp_now(),
            _format_number(time_sec),
            _format_number(flow_rate, 2),
            _format_number(total_litres, 3),
            _format_number(leak_status),
            source_file,
            session_label,
        ]
    )


def collect(
    port: str,
    baud_rate: int,
    timeout: float,
    reconnect_seconds: float,
    duration_seconds: float,
    session_label: str,
    output_path: Path,
    normal_path: Optional[Path],
    suspected_path: Optional[Path],
    unknown_path: Optional[Path],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for path in (normal_path, suspected_path, unknown_path):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    raw_file = output_path.open("a", newline="", encoding="utf-8")
    normal_file = normal_path.open("a", newline="", encoding="utf-8") if normal_path else None
    suspected_file = suspected_path.open("a", newline="", encoding="utf-8") if suspected_path else None
    unknown_file = unknown_path.open("a", newline="", encoding="utf-8") if unknown_path else None

    raw_writer = csv.writer(raw_file)
    normal_writer = csv.writer(normal_file) if normal_file else None
    suspected_writer = csv.writer(suspected_file) if suspected_file else None
    unknown_writer = csv.writer(unknown_file) if unknown_file else None

    if output_path.stat().st_size == 0:
        raw_writer.writerow(RAW_COLUMNS)
    if normal_path and normal_path.stat().st_size == 0:
        normal_writer.writerow(RAW_COLUMNS)
    if suspected_path and suspected_path.stat().st_size == 0:
        suspected_writer.writerow(RAW_COLUMNS)
    if unknown_path and unknown_path.stat().st_size == 0:
        unknown_writer.writerow(RAW_COLUMNS)

    start = time.monotonic()
    connection: Optional[serial.Serial] = None
    logging.info("Collecting from %s at %s baud", port, baud_rate)

    try:
        while duration_seconds <= 0 or time.monotonic() - start < duration_seconds:
            if connection is None or not connection.is_open:
                try:
                    connection = _open_serial(port, baud_rate, timeout)
                    logging.info("Serial connection opened")
                except serial.SerialException as exc:
                    logging.error("Cannot open serial port %s: %s", port, exc)
                    logging.info("Retrying in %.1f seconds", reconnect_seconds)
                    time.sleep(reconnect_seconds)
                    continue

            try:
                line = connection.readline().decode("utf-8", errors="replace").strip()
            except (serial.SerialException, OSError) as exc:
                logging.error("Serial read failed: %s", exc)
                connection.close()
                connection = None
                time.sleep(reconnect_seconds)
                continue

            if not line:
                continue

            row = _parse_serial_row(line)
            if row is None:
                continue

            leak_status = row[3]
            label = session_label
            if session_label == "mixed":
                if leak_status is not None and leak_status > 0:
                    label = "suspected"
                elif leak_status == 0:
                    label = "normal"
                else:
                    label = "unknown"

            _write_row(raw_writer, row, output_path.name, label)
            raw_file.flush()

            if label == "normal" and normal_writer:
                _write_row(normal_writer, row, normal_path.name, label)
                normal_file.flush()
            elif label == "suspected" and suspected_writer:
                _write_row(suspected_writer, row, suspected_path.name, label)
                suspected_file.flush()
            elif label == "unknown" and unknown_writer:
                _write_row(unknown_writer, row, unknown_path.name, label)
                unknown_file.flush()

            print(
                f"{_timestamp_now()}  flow={_format_number(row[1], 2)} L/min  "
                f"total={_format_number(row[2], 3)} L  "
                f"status={_format_number(row[3])}  label={label}"
            )
    except KeyboardInterrupt:
        logging.info("Collection stopped by user")
    finally:
        if connection and connection.is_open:
            connection.close()
        raw_file.close()
        if normal_file:
            normal_file.close()
        if suspected_file:
            suspected_file.close()
        if unknown_file:
            unknown_file.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=SETTINGS.com_port or None)
    parser.add_argument("--baud", type=int, default=SETTINGS.baud_rate)
    parser.add_argument("--timeout", type=float, default=SETTINGS.serial_timeout)
    parser.add_argument("--reconnect", type=float, default=SETTINGS.serial_reconnect_seconds)
    parser.add_argument("--duration-seconds", type=float, default=0)
    parser.add_argument(
        "--session-label",
        choices=["normal", "suspected", "mixed"],
        default=SETTINGS.default_session_label,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--normal-output", type=Path)
    parser.add_argument("--suspected-output", type=Path)
    parser.add_argument("--unknown-output", type=Path)
    parser.add_argument("--list-ports", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, SETTINGS.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.list_ports:
        _list_ports()
        return 0
    if not args.port:
        print("COM_PORT is not configured.")
        _list_ports()
        print("Pass --port COM9, or change COM_PORT in config.py.")
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = args.output or (SETTINGS.raw_data_dir / f"esp32_{timestamp}.csv")
    normal_path = args.normal_output or (
        SETTINGS.raw_data_dir / "normal" / f"normal_{timestamp}.csv"
    )
    suspected_path = args.suspected_output or (
        SETTINGS.raw_data_dir / "suspected" / f"suspected_{timestamp}.csv"
    )
    unknown_path = args.unknown_output or (
        SETTINGS.raw_data_dir / "unknown" / f"unknown_{timestamp}.csv"
    )

    collect(
        port=args.port,
        baud_rate=args.baud,
        timeout=args.timeout,
        reconnect_seconds=args.reconnect,
        duration_seconds=args.duration_seconds,
        session_label=args.session_label,
        output_path=output_path,
        normal_path=normal_path,
        suspected_path=suspected_path,
        unknown_path=unknown_path,
    )
    print(f"Raw CSV saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

