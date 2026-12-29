"""Local project settings. Override hardware settings with command-line arguments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

APP_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    com_port: str
    baud_rate: int
    serial_timeout: float
    serial_reconnect_seconds: float
    log_level: str
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    test_data_dir: Path
    models_dir: Path
    data_reference_timestamp: Optional[str]
    default_session_label: str
    model_path: Path
    feature_config_path: Path
    live_log_path: Path
    dashboard_refresh_seconds: float
    dashboard_max_points: int


def load_settings() -> Settings:
    data_dir = (APP_ROOT / "data").resolve()
    models_dir = (APP_ROOT / "models").resolve()

    return Settings(
        com_port="COM9",
        baud_rate=115200,
        serial_timeout=1.0,
        serial_reconnect_seconds=5.0,
        log_level="INFO",
        data_dir=data_dir,
        raw_data_dir=(data_dir / "raw").resolve(),
        processed_data_dir=(data_dir / "processed").resolve(),
        test_data_dir=(data_dir / "test").resolve(),
        models_dir=models_dir,
        data_reference_timestamp=None,
        default_session_label="mixed",
        model_path=(models_dir / "isolation_forest.joblib").resolve(),
        feature_config_path=(models_dir / "feature_config.json").resolve(),
        live_log_path=(data_dir / "processed" / "live_detections.csv").resolve(),
        dashboard_refresh_seconds=2.0,
        dashboard_max_points=300,
    )


SETTINGS = load_settings()

