# AI-Based Predictive Water Leak Detection System

## Architecture

```text
ESP32 + YF-S201
      |
      | USB Serial CSV:
      | time_sec,flow_rate,total_litres,leak_status
      v
collect_data.py
      |
      | UTC timestamp + session label
      | raw CSV
      v
preprocessing.py
      |
      | clean, validate, chronological sorting
      | processed CSV
      v
feature_engineering.py
      |
      | 10s / 30s / 60s rolling windows
      v
train_model.py
      |
      | Isolation Forest
      | candidate comparison
      v
live_detection.py
      |
      | live ML prediction
      | alert levels 1-4
      v
dashboard/app.py
```

The existing ESP32 `leak_status` is rule-based. It is recorded separately and
is not automatically treated as a machine-learning label.

## Windows setup

Open PowerShell in this project directory.

```powershell
py -3 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All packages are installed inside `.venv`. The system/global Python is not
modified.

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

No `.env` file is used. The default ESP32 port in `config.py` is COM9.
Use `--port` to override it at runtime:

```powershell
python src\collect_data.py --port COM9 --session-label mixed
```

## Find the ESP32 COM port

1. Connect ESP32 by USB.
2. Open Device Manager.
3. Expand Ports (COM & LPT).
4. Find USB Serial/CP210x/CH340 and note the COM number.
5. Use that number with `--port`, or change the `COM_PORT` constant in
   `config.py`.

Or run:

```powershell
python src\collect_data.py --list-ports
```

## Collect data

The ESP32 must send:

```text
time_sec,flow_rate,total_litres,leak_status
1,0.00,0.000,0
```

Run:

```powershell
python src\collect_data.py --session-label mixed
```

Stop with Ctrl+C. For a one-hour collection:

```powershell
python src\collect_data.py --session-label mixed --duration-seconds 3600
```

`normal` should only be used when the session is known to contain normal
household usage. `suspected` is for controlled leak experiments. `mixed` uses
the existing rule-based `leak_status` only to split output files.

Files:

- `data/raw/esp32_<timestamp>.csv`
- `data/raw/normal/normal_<timestamp>.csv`
- `data/raw/suspected/suspected_<timestamp>.csv`
- `data/raw/unknown/unknown_<timestamp>.csv`

## Preprocess data

Collector CSV files already contain UTC timestamps:

```powershell
python src\preprocessing.py --input "data\raw\**\*.csv"
```

Output:

```text
data/processed/processed_readings.csv
```

For old CSV files without a timestamp column:

```powershell
python src\preprocessing.py --input "old_data\*.csv" --reference-time "2026-12-29T21:43:25Z"
```

The reference time must be the UTC timestamp at which `time_sec` was 0.
The script refuses to fabricate an unknown timestamp.

## Run the dashboard

With the project virtual environment active:

```powershell
streamlit run dashboard\app.py
```

Open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

The dashboard reads the latest `data/raw/esp32_*.csv` collector file. It
automatically falls back to `data/processed/processed_readings.csv`.

When `live_detection.py` is available, it should write
`data/processed/live_detections.csv`. The dashboard then displays ML status,
alert history, and ML event download. Without a trained model, the dashboard
still displays rule-based ESP32 status and model unavailable.

## Train the ML model

First collect real household data. Do not use synthetic data as actual
household behavior.

```powershell
python src\collect_data.py --port COM9 --session-label normal
python src\preprocessing.py --input "data\raw\**\*.csv"
python src\feature_engineering.py
python src\train_model.py --compare --contamination 0.03
```

Training requirements:

- At least 100 complete feature rows
- At least 50 normal-labelled rows before the chronological 80/20 split
- `session_label == normal` only for Isolation Forest training
- `session_label == suspected` is only a pseudo label, not verified truth
- `ground_truth` or `is_leak` with values 0/1 enables real-label evaluation

The model is saved to `models/isolation_forest.joblib`.
Feature configuration is saved to `models/feature_config.json`.
Training summary is saved to `models/training_summary.json`.

Contamination controls the expected fraction of anomalies. Start at 0.03.
Lower contamination reduces false positives but may miss leaks. Higher
contamination catches more anomalies but creates more false alarms.

## Evaluate

```powershell
python src\evaluate_model.py
```

With verified `ground_truth` or `is_leak` labels, output includes precision,
recall, F1, false-positive rate, confusion matrix, and detection delay.
Without verified labels, metrics use pseudo labels and are explicitly marked
not real leak accuracy.

## Verified controlled-leak labels

Create `data/test/labels_template.csv` rows with exact feature timestamps:

```csv
timestamp,ground_truth,is_leak
2026-12-29T17:10:25.691000Z,1,
2026-12-29T17:10:26.691000Z,0,
```

Use either `ground_truth` or `is_leak`, not both. Values:

- `0` = verified normal
- `1` = verified leak

Merge labels into feature rows:

```powershell
python src\merge_labels.py --features data\processed\features.csv --labels data\test\labels_template.csv --output data\test\features_labeled.csv
```

Evaluate with real labels:

```powershell
python src\evaluate_model.py --input data\test\features_labeled.csv --model models\isolation_forest.joblib --output models\evaluation.json
```

Only verified controlled-leak labels produce real precision, recall, F1,
false-positive rate, confusion matrix, and detection delay.

## Algorithm comparison

### Isolation Forest

Advantages:

- Designed for unsupervised anomaly detection
- Handles many numeric features
- Fast training and prediction
- Does not require labelled leaks
- Good starting point for household data

Disadvantages:

- Learns only the training distribution
- A normal-but-new activity can look anomalous
- Contamination is an expected anomaly fraction, not a leak probability
- A slow leak may remain close to normal flow

### Local Outlier Factor

Advantages:

- Detects local density differences
- Useful for unusual clusters or local patterns
- Novelty mode can score new readings

Disadvantages:

- Sensitive to `n_neighbors`
- Expensive on large datasets
- Local density can be unstable with sparse household patterns
- Requires scaling

### One-Class SVM

Advantages:

- Can learn a nonlinear normal boundary
- Useful when normal data forms a compact region
- Strong candidate for small, clean normal datasets

Disadvantages:

- Sensitive to gamma and nu
- Scaling is required
- Training/prediction can be slow
- Difficult to tune with no verified labels

### Random Forest

Advantages:

- Strong supervised classifier when verified labels exist
- Handles nonlinear interactions
- Provides feature importance
- Can learn known tap, bucket, and leak patterns

Disadvantages:

- Requires verified labelled leak data
- Poorly labelled data creates a poor classifier
- Can overfit rare leak examples
- Cannot detect novel leak patterns well
- Not suitable for unsupervised household learning

## Contamination and threshold tuning

Contamination is the expected fraction of anomalies in the training/test
distribution. Start at `0.03`. Lower it to reduce false positives. Raise it
only when verified evaluation shows missed anomalies.

Isolation Forest decision scores are compared with threshold `0.0`.
Anomaly prediction is `-1`, normal is `1`. The threshold is saved in the
artifact. Tune only after verified labels and false-positive review.

Do not tune against `session_label == suspected`; that label is rule-based
metadata, not verified ground truth.

## Live ML detection

After model training:

```powershell
python src\live_detection.py --port COM9 --warmup-seconds 60
```

Live detection:

- Reads continuous ESP32 CSV
- Builds 10/30/60-second rolling features
- Applies Isolation Forest
- Logs events to `data/processed/live_detections.csv`
- Suppresses repeated alerts with cooldown
- Never automatically shuts off water

Alert levels:

1. Normal Usage
2. Suspicious Water Usage
3. Possible Continuous Leak
4. Critical Leak Alert

Level 4 requires sustained suspicious flow or a very long continuous flow.
An ML anomaly is not proof of a leak. Normal tap use, bucket filling,
washing machine use, irrigation, sensor noise, or a sensor fault can cause
anomaly scores.

## ESP32 Python alert protocol

Python sends:

```text
HEARTBEAT\n
ALERT,NORMAL,1,1,0.304935,No sustained anomaly\n
ALERT,WARNING,2,-1,-0.058593,Sudden unusually high flow may be a burst\n
ALERT,LEAK_DETECTED,3,-1,-0.120000,Slow flow persisted 5 minutes with ML anomaly\n
ALERT,CRITICAL,4,-1,-0.150000,Slow flow persisted 10 minutes with ML anomaly\n
```

Protocol fields:

```text
ALERT,state,level,ml_prediction,ml_score,reason
```

`ml_prediction` is `-1` for anomaly and `1` for normal. `ml_score` is the
Isolation Forest decision score. ESP32 receives the ML fields and uses the
confirmed state/level for buzzer control.

ESP32 sends existing CSV:

```text
time_sec,flow_rate,total_litres,leak_status
1,0.00,0.000,0
```

Python reads the CSV and sends alert commands. ESP32 controls the buzzer:

- NORMAL: buzzer off
- WARNING: dashboard/serial warning only, no buzzer
- LEAK_DETECTED: two short buzzer beeps, cooldown 10 seconds
- CRITICAL: rapid continuous buzzer

WARNING has no buzzer so normal tap and bucket-filling bursts do not create
unnecessary physical alarms. LEAK_DETECTED/CRITICAL require sustained evidence
or a validated critical rule.

## ESP32 wiring

YF-S201:

- sensor red -> ESP32 5V
- sensor black -> ESP32 GND
- sensor yellow -> ESP32 GPIO25

Buzzer:

- buzzer + -> ESP32 GPIO26
- buzzer - -> ESP32 GND

If the buzzer is active-high and requires more current, use a transistor,
flyback diode where appropriate, and a separate 5V supply. Do not connect a
high-current buzzer directly to ESP32 GPIO26.

Upload `arduino/esp32_water_leak_detector/esp32_water_leak_detector.ino`
with Arduino IDE:

1. Board: ESP32 Dev Module
2. Port: COM9 or current ESP32 bridge
3. Baud: 115200
4. Upload
5. Open Serial Monitor only for debugging
6. Close Serial Monitor before running Python

The Arduino code:

- counts YF-S201 pulses
- calculates flow L/min
- calculates total litres
- sends CSV every second
- parses Python HEARTBEAT/ALERT commands
- applies ESP32 hysteresis
- controls buzzer
- uses rule-based safety fallback if Python heartbeat times out

Python disconnect fallback:

- after 15 seconds without HEARTBEAT or ALERT
- uses continuous duration and rule status
- can enter WARNING/LEAK_DETECTED/CRITICAL
- does not automatically shut off water

No automatic solenoid shutoff is implemented. A solenoid valve must use a
separate validated critical-event safety rule, relay driver, fail-safe power,
manual override, and physical safety review.

## Data behavior

- Invalid numeric values become missing.
- Negative flow, total, time, or status become missing.
- Flow/total/time missing values interpolate only within the same source file,
  up to three consecutive rows.
- Rows missing timestamp, flow, or total are removed.
- Missing `leak_status` remains missing.
- Rows are sorted chronologically.
- Duplicate timestamp/source-file rows keep the last row.
- `session_label` is metadata, not verified ground truth.

An anomaly does not always mean a leak. Normal tap use, bucket filling,
washing machine use, irrigation, or a sensor issue can also create unusual
patterns.
