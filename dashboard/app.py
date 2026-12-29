"""Professional Streamlit dashboard for the water leak detection system."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st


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

CSS = """
<style>
:root {
  --bg: #0b0f14;
  --panel: #111820;
  --panel-2: #151e28;
  --border: rgba(255,255,255,.08);
  --text: #edf4f7;
  --muted: #8d9aa4;
  --accent: #28c7d8;
  --accent-soft: rgba(40,199,216,.12);
  --good: #58d68d;
  --warn: #f2b84b;
  --danger: #ff6b6b;
}

.stApp {
  background: var(--bg);
  color: var(--text);
}

[data-testid="stSidebar"] {
  background: #0e141b;
  border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div {
  padding-top: 24px;
}

.block-container {
  padding-top: 24px;
  padding-bottom: 32px;
  max-width: 1500px;
}

h1, h2, h3, p, label, span, div {
  color: var(--text);
}

h1 {
  font-size: 28px;
  font-weight: 600;
  letter-spacing: -0.02em;
  margin-bottom: 4px;
}

h2 {
  font-size: 18px;
  font-weight: 600;
  letter-spacing: -0.01em;
}

h3 {
  font-size: 14px;
  font-weight: 600;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 4px 8px 20px;
  color: var(--text);
  font-size: 14px;
  font-weight: 600;
}

.brand-mark {
  width: 24px;
  height: 24px;
  border: 2px solid var(--accent);
  border-radius: 7px;
  position: relative;
}

.brand-mark::after {
  content: "";
  position: absolute;
  left: 5px;
  right: 5px;
  top: 9px;
  height: 2px;
  background: var(--accent);
  box-shadow: 0 -5px 0 rgba(40,199,216,.55), 0 5px 0 rgba(40,199,216,.55);
}

.eyebrow {
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: .08em;
  margin-bottom: 4px;
}

.subtle {
  color: var(--muted);
  font-size: 13px;
}

.status-line {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--muted);
  font-size: 13px;
}

.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--good);
  box-shadow: 0 0 0 3px rgba(88,214,141,.10);
}

.status-dot.warn {
  background: var(--warn);
  box-shadow: 0 0 0 3px rgba(242,184,75,.10);
}

.status-dot.danger {
  background: var(--danger);
  box-shadow: 0 0 0 3px rgba(255,107,107,.10);
}

.status-dot.off {
  background: var(--muted);
  box-shadow: none;
}

.metric-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px;
  min-height: 118px;
}

.metric-label {
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: .06em;
  margin-bottom: 10px;
}

.metric-value {
  color: var(--text);
  font-size: 30px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  line-height: 1;
}

.metric-unit {
  color: var(--muted);
  font-size: 12px;
  margin-top: 8px;
}

.panel {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px;
}

.panel-title {
  color: var(--text);
  font-size: 14px;
  font-weight: 600;
  margin-bottom: 4px;
}

.panel-caption {
  color: var(--muted);
  font-size: 12px;
  margin-bottom: 16px;
}

.alert-chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 10px;
  border-radius: 8px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 12px;
  font-weight: 600;
}

.alert-chip.warn {
  background: rgba(242,184,75,.12);
  color: var(--warn);
}

.alert-chip.danger {
  background: rgba(255,107,107,.12);
  color: var(--danger);
}

.footer-note {
  color: var(--muted);
  font-size: 11px;
  padding-top: 12px;
}

[data-testid="stDataFrame"] {
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}

[data-testid="stDownloadButton"] button,
[data-testid="stButton"] button {
  background: #18232d;
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 8px;
}

[data-testid="stDownloadButton"] button:hover,
[data-testid="stButton"] button:hover {
  border-color: rgba(40,199,216,.45);
  color: var(--accent);
}

.stTabs [data-baseweb="tab-list"] {
  gap: 20px;
}

.stTabs [data-baseweb="tab"] {
  color: var(--muted);
}

.stTabs [aria-selected="true"] {
  color: var(--accent);
}
</style>
"""


def _latest_raw_csv() -> Optional[Path]:
    raw_dir = SETTINGS.raw_data_dir
    if not raw_dir.exists():
        return None
    primary = list(raw_dir.glob("esp32_*.csv"))
    candidates = primary or list(raw_dir.rglob("*.csv"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(
            frame["timestamp"], utc=True, errors="coerce"
        )
    for column in ["time_sec", "flow_rate", "total_litres", "leak_status"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _load_live_data() -> tuple[pd.DataFrame, str]:
    raw_path = _latest_raw_csv()
    if raw_path:
        try:
            frame = _load_csv(raw_path)
            if "flow_rate" in frame.columns:
                return frame, str(raw_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            pass

    processed = SETTINGS.processed_data_dir / "processed_readings.csv"
    if processed.exists():
        try:
            frame = _load_csv(processed)
            if "flow_rate" in frame.columns:
                return frame, str(processed)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            pass

    return pd.DataFrame(columns=RAW_COLUMNS), "No data source"


def _load_live_log() -> pd.DataFrame:
    path = SETTINGS.live_log_path
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = _load_csv(path)
        return frame
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    frame = frame.copy()
    if "timestamp" not in frame.columns:
        frame["timestamp"] = pd.NaT
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp", "flow_rate"])
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    return frame


def _daily_consumption(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "total_litres" not in frame.columns:
        return pd.DataFrame(columns=["date", "litres"])
    daily = frame[["timestamp", "total_litres"]].dropna().copy()
    if daily.empty:
        return pd.DataFrame(columns=["date", "litres"])
    daily["date"] = daily["timestamp"].dt.tz_convert("Asia/Kolkata").dt.date
    daily = daily.groupby("date", as_index=False)["total_litres"].agg(
        ["min", "max"]
    )
    daily["litres"] = (daily["max"] - daily["min"]).clip(lower=0)
    daily = daily.rename(columns={"date": "date"})[["date", "litres"]]
    return daily


def _status_from_rule(frame: pd.DataFrame) -> tuple[str, str, str]:
    if frame.empty:
        return "No data", "off", "Waiting for ESP32 readings"
    status = frame["leak_status"].dropna().iloc[-1] if "leak_status" in frame.columns else None
    if status is None:
        return "Rule status unavailable", "off", "ESP32 leak_status is missing"
    if float(status) > 0:
        return "Rule alert", "danger", "Existing ESP32 rule-based status is active"
    return "Rule normal", "good", "Existing ESP32 rule-based status is 0"


def _status_from_ml(log: pd.DataFrame) -> tuple[str, str, str]:
    if log.empty:
        return "ML model unavailable", "off", "No live detection log or trained model"
    if "ml_prediction" not in log.columns:
        return "ML prediction unavailable", "off", "Live log has no ml_prediction"
    prediction = log["ml_prediction"].dropna().iloc[-1]
    if float(prediction) == -1:
        return "ML anomaly", "warn", "Latest rolling-window prediction is anomalous"
    return "ML normal", "good", "Latest rolling-window prediction is normal"


def _metric_card(label: str, value: str, unit: str) -> str:
    return (
        '<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-unit">{unit}</div>'
        "</div>"
    )


def _status_chip(text: str, kind: str) -> str:
    return (
        f'<span class="alert-chip {kind}">'
        f'<span class="status-dot {kind}"></span>{text}</span>'
    )


st.set_page_config(
    page_title="Water Leak Monitor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CSS, unsafe_allow_html=True)

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark"></span>'
        "Water Leak Monitor</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="status-line"><span class="status-dot"></span>'
        "Dashboard online</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Data source</div>', unsafe_allow_html=True)
    st.caption("Latest ESP32 collector CSV")
    st.markdown('<div class="eyebrow">Refresh</div>', unsafe_allow_html=True)
    refresh = st.slider(
        "Live refresh seconds",
        min_value=1,
        max_value=10,
        value=int(SETTINGS.dashboard_refresh_seconds),
        step=1,
        label_visibility="collapsed",
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Safety</div>', unsafe_allow_html=True)
    st.info(
        "An ML anomaly is not automatic proof of a leak. "
        "No automatic shutoff is performed."
    )

st.markdown('<div class="eyebrow">IoT water monitoring</div>', unsafe_allow_html=True)
st.title("Water Leak Monitor")
st.markdown(
    '<div class="subtle">Live flow, rule-based ESP32 status, ML model status, '
    "and consumption history</div>",
    unsafe_allow_html=True,
)

frame, source = _load_live_data()
frame = _clean_frame(frame)
live_log = _load_live_log()


@st.fragment(run_every=refresh)
def live_section() -> None:
    current, source_name = _load_live_data()
    current = _clean_frame(current)
    current_log = _load_live_log()

    if current.empty:
        st.warning(
            "No live readings found. Start the ESP32 collector, then refresh this page."
        )
        return

    latest = current.iloc[-1]
    flow = float(latest.get("flow_rate", 0.0))
    total = float(latest.get("total_litres", 0.0))
    timestamp = latest["timestamp"].to_pydatetime()
    utc_text = timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    rule_text, rule_kind, rule_detail = _status_from_rule(current)
    ml_text, ml_kind, ml_detail = _status_from_ml(current_log)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            _metric_card("Flow rate", f"{flow:.2f}", "litres per minute"),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _metric_card("Total consumption", f"{total:.3f}", "litres"),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _metric_card("Rule-based status", rule_text, rule_detail),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            _metric_card("ML status", ml_text, ml_detail),
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([3, 1])
    with left:
        chart = current.tail(SETTINGS.dashboard_max_points).copy()
        chart = chart.set_index("timestamp")
        st.markdown(
            '<div class="panel-title">Live flow rate</div>'
            '<div class="panel-caption">Latest readings from the ESP32 collector</div>',
            unsafe_allow_html=True,
        )
        st.line_chart(chart["flow_rate"], height=330, color="#28c7d8")
    with right:
        st.markdown(
            '<div class="panel-title">System status</div>'
            '<div class="panel-caption">Rule and ML outputs remain separate</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            _status_chip(rule_text, rule_kind),
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            _status_chip(ml_text, ml_kind),
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="status-line"><span class="status-dot"></span>'
            f"Reading: {utc_text}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="footer-note">Source: {Path(source_name).name}</div>',
            unsafe_allow_html=True,
        )


live_section()

st.markdown("<br>", unsafe_allow_html=True)
tab_history, tab_consumption, tab_model, tab_download = st.tabs(
    ["Alert history", "Daily consumption", "Model status", "CSV download"]
)

with tab_history:
    st.markdown(
        '<div class="panel-title">Leak alert history</div>'
        '<div class="panel-caption">ML events appear here when live_detection.py '
        "writes live_detections.csv</div>",
        unsafe_allow_html=True,
    )
    if live_log.empty:
        st.info("No live detection events yet.")
    else:
        display_columns = [
            column
            for column in [
                "timestamp",
                "alert_level",
                "alert_name",
                "ml_prediction",
                "ml_score",
                "flow_rate",
                "continuous_duration",
                "message",
            ]
            if column in live_log.columns
        ]
        history = live_log[display_columns].copy()
        if "alert_level" in history.columns:
            history = history[pd.to_numeric(history["alert_level"], errors="coerce") > 1]
        st.dataframe(
            history.tail(100).sort_values("timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

with tab_consumption:
    daily = _daily_consumption(frame)
    if daily.empty:
        st.info("Daily consumption requires total_litres readings.")
    else:
        st.markdown(
            '<div class="panel-title">Daily water consumption</div>'
            '<div class="panel-caption">Estimated from first and last cumulative '
            "total_litres within each local day</div>",
            unsafe_allow_html=True,
        )
        chart_daily = daily.set_index("date")
        st.bar_chart(chart_daily["litres"], height=300, color="#28c7d8")
        st.dataframe(daily, use_container_width=True, hide_index=True)

with tab_model:
    model_exists = SETTINGS.model_path.exists()
    feature_exists = SETTINGS.feature_config_path.exists()
    st.markdown(
        '<div class="panel-title">Model status</div>'
        '<div class="panel-caption">Training and live detection are separate '
        "from the dashboard</div>",
        unsafe_allow_html=True,
    )
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            _metric_card(
                "Model artifact",
                "Ready" if model_exists else "Unavailable",
                str(SETTINGS.model_path),
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            _metric_card(
                "Feature config",
                "Ready" if feature_exists else "Unavailable",
                str(SETTINGS.feature_config_path),
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            _metric_card(
                "Live log",
                "Connected" if SETTINGS.live_log_path.exists() else "Unavailable",
                str(SETTINGS.live_log_path),
            ),
            unsafe_allow_html=True,
        )
    if not model_exists:
        st.warning(
            "No trained model artifact found. Train the model first. "
            "The dashboard still displays rule-based ESP32 status."
        )

with tab_download:
    st.markdown(
        '<div class="panel-title">CSV download</div>'
        '<div class="panel-caption">Download current source data or live events</div>',
        unsafe_allow_html=True,
    )
    if frame.empty:
        st.info("No data available for download.")
    else:
        st.download_button(
            "Download current readings",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name="water_readings.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if live_log.empty:
        st.info("No live detection log available.")
    else:
        st.download_button(
            "Download live detection log",
            data=live_log.to_csv(index=False).encode("utf-8"),
            file_name="live_detections.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.markdown(
    '<div class="footer-note">Rule-based ESP32 status and ML predictions '
    "are separate. An anomaly does not always mean a leak.</div>",
    unsafe_allow_html=True,
)
