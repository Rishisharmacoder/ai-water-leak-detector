# AI Water Leak Detector — Project Guide

This guide contains the complete project workflow, all common commands, current model status, evaluation limitations, ESP32 protocol, wiring, dashboard, and project diagrams.

## 1. Project goal

Build an AI-based predictive water leak detection system using:

- ESP32
- YF-S201 water flow sensor
- USB serial communication
- Python machine learning
- Isolation Forest anomaly detection
- ESP32 buzzer control
- Streamlit dashboard

The system learns normal household water usage and detects suspicious patterns. It does not automatically shut off water.

## 2. Current project status

Current status:

- Python ML pipeline complete
- Isolation Forest model trained
- 314 normal training rows
- 79 chronological test rows
- 31 features
- 10/30/60-second rolling windows
- live detection script complete
- ESP32 Arduino sketch complete
- Python → ESP32 alert protocol complete
- ESP32 buzzer control complete
- Python disconnect fallback complete
- Streamlit dashboard complete
- 8 tests passed
- ESP32 Arduino sketch compiled successfully
- no verified controlled-leak labels
- real leak accuracy unknown
- no automatic solenoid shutoff

Current model artifact:

```text
models/isolation_forest.joblib
```

Current feature config:

```text
models/feature_config.json
```

Current training summary:

```text
models/training_summary.json
```

Current evaluation:

```text
models/evaluation.json
```

## 3. Project images

All project diagrams are together below.

### Architecture

![Architecture](docs/images/architecture.svg)

### Wiring

![Wiring](docs/images/wiring.svg)

### Alert states

![Alert states](docs/images/alert_states.svg)

### Serial protocol

![Serial protocol](docs/images/serial_protocol.svg)

## 4. Architecture

```text
ESP32 + YF-S201
    |
    | USB Serial CSV
    v
collect_data.py
    |
    | UTC timestamp + source_file + session_label
    v
preprocessing.py
    |
    | clean chronological readings
    v
feature_engineering.py
    |
    | 10 / 30 / 60-second windows
    v
train_model.py
    |
    | Isolation Forest
    v
models/isolation_forest.joblib
    |
    v
live_detection.py
    |
    | ML anomaly + intelligent state
    | ALERT / HEARTBEAT over USB serial
    v
ESP32 buzzer
    |
    v
Streamlit dashboard
```

## 5. Hardware wiring

YF-S201:

```text
red    -> ESP32 5V
black  -> ESP32 GND
yellow -> ESP32 GPIO25
```

Buzzer:

```text
buzzer + -> ESP32 GPIO26
buzzer - -> ESP32 GND
```

For a high-current buzzer:

- use NPN/MOSFET transistor
- use separate 5V supply
- use flyback diode if relay/coils are used
- do not drive high-current buzzer directly from GPIO26

## 6. ESP32 CSV protocol

ESP32 sends:

```text
time_sec,flow_rate,total_litres,leak_status
1,0.00,0.000,0
2,1.20,0.020,0
3,1.35,0.043,0
```

Columns:

- `time_sec`: ESP32 elapsed seconds
- `flow_rate`: litres per minute
- `total_litres`: cumulative litres
- `leak_status`: existing ESP32 rule-based status

`leak_status` is rule-based. It is not verified ML ground truth.

## 7. Python → ESP32 alert protocol

Python sends:

```text
HEARTBEAT
ALERT,NORMAL,1,1,0.304935,No sustained anomaly
ALERT,WARNING,2,-1,-0.058593,Sudden high flow may be burst
ALERT,LEAK_DETECTED,3,-1,-0.120000,Slow flow persisted 5 minutes
ALERT,CRITICAL,4,-1,-0.150000,Slow flow persisted 10 minutes
```

Fields:

```text
ALERT,state,level,ml_prediction,ml_score,reason
```

- `ml_prediction=-1`: anomaly
- `ml_prediction=1`: normal
- `ml_score`: Isolation Forest decision score
- `state`: NORMAL / WARNING / LEAK_DETECTED / CRITICAL
- `level`: 1 / 2 / 3 / 4

## 8. Alert states

### NORMAL

- no sustained anomaly
- no rule alert
- buzzer off

### WARNING

- ML anomaly or rule alert
- sudden high-flow jump
- high flow continued 10 seconds with ML anomaly
- buzzer off
- dashboard/serial review

WARNING has no buzzer to avoid normal tap/bucket filling false alarms.

### LEAK_DETECTED

- slow flow `0.05–1.0 L/min` + ML anomaly for 300 seconds
- rule status active 300 seconds
- high flow `>=25 L/min` + ML anomaly for 120 seconds
- two short buzzer beeps
- 10-second buzzer cooldown

### CRITICAL

- slow flow `0.05–1.0 L/min` + ML anomaly for 600 seconds
- rule status active 600 seconds
- high flow `>=25 L/min` + ML anomaly for 300 seconds
- rapid continuous buzzer

An anomaly is not definite proof of a leak.

## 9. Hysteresis and cooldown

Python hysteresis:

- NORMAL: 3 consecutive NORMAL readings
- WARNING: 2 consecutive WARNING readings
- LEAK_DETECTED: 2 consecutive LEAK_DETECTED readings
- CRITICAL: 2 consecutive CRITICAL readings

ESP32 hysteresis:

- NORMAL: 3 consecutive Python commands
- WARNING/LEAK/CRITICAL: 2 consecutive Python commands

Alert cooldown:

- Level 2: 300 seconds
- Level 3: 600 seconds
- Level 4: 900 seconds
- ESP32 LEAK beep cooldown: 10 seconds

## 10. Python disconnect fallback

ESP32 expects:

- `HEARTBEAT`
- or `ALERT,...`

within 15 seconds.

If Python disconnects:

- ESP32 uses basic rule fallback
- continuous duration
- rule status
- high-flow duration
- slow-flow duration

Fallback:

- slow flow 300 seconds -> LEAK_DETECTED
- rule status 300 seconds -> LEAK_DETECTED
- high flow 60 seconds -> LEAK_DETECTED
- high flow 30 seconds -> WARNING
- slow flow 600 seconds -> CRITICAL
- rule status 600 seconds -> CRITICAL
- high flow 300 seconds -> CRITICAL

Fallback does not shut off water.

## 11. Current model status

Current model:

```text
isolation_forest
314 normal training rows
79 chronological test rows
31 features
contamination 0.03
real_labels false
```

Current model is trained on real household normal data confirmed by the user.

Current data has no verified controlled-leak labels.

Therefore:

- real precision unknown
- real recall unknown
- real F1 unknown
- real false-positive rate unknown
- real detection delay unknown
- real leak accuracy unknown

Current evaluation uses pseudo labels:

```text
session_label == suspected
```

Pseudo labels are not real leak labels.

Current pseudo evaluation:

```text
precision = 0
recall = 0
f1 = 0
false_positive_rate = 0.13740458015267176
```

This output is not real leak accuracy.

## 12. Current live log

Current live log:

```text
data/processed/live_detections.csv
```

Current log:

- 147 lines
- 2 Level 2 anomalies
- 0 Level 3 alerts
- 0 Level 4 alerts

Current anomaly examples:

```text
flow=27.07 L/min
ml_prediction=-1
alert_level=2
Suspicious Water Usage
```

and:

```text
flow=0.0 L/min
ml_prediction=-1
alert_level=2
Suspicious Water Usage
```

Zero flow alone is not leak evidence. It may be a rolling-window transition.

## 13. Common commands

All common commands are together below.

### Open project + activate virtual environment

```powershell
cd "E:\IOT Lab\water leek"
.\\.venv\\Scripts\\Activate.ps1
```

If activation blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

### Verify packages

```powershell
python -c "import numpy,pandas,sklearn,matplotlib,seaborn,serial,joblib,streamlit; print('ALL_IMPORTS_OK')"
```

### List COM ports

```powershell
python src\collect_data.py --list-ports
```

### Test COM9

```powershell
python -c "import serial; s=serial.Serial('COM9',115200,timeout=1); print('COM9_OPEN_OK'); s.close()"
```

### Compile Python

```powershell
python -m py_compile config.py src\collect_data.py src\preprocessing.py src\feature_engineering.py src\train_model.py src\evaluate_model.py src\live_detection.py src\merge_labels.py dashboard\app.py
```

### Run tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

### Verify model

```powershell
python -c "import joblib; a=joblib.load('models/isolation_forest.joblib'); print(a['model_name'],a['train_rows'],a['test_rows'],a['real_labels'],len(a['feature_names']))"
```

### Run evaluation

```powershell
python src\evaluate_model.py --input data\processed\features.csv --model models\isolation_forest.joblib --output models\evaluation.json
```

### Collect normal data

```powershell
python src\collect_data.py --port COM9 --session-label normal
```

Stop:

```text
Ctrl+C
```

One-hour collection:

```powershell
python src\collect_data.py --port COM9 --session-label normal --duration-seconds 3600
```

### Controlled leak collection

```powershell
python src\collect_data.py --port COM9 --session-label suspected --duration-seconds 600
```

`suspected` is not verified ground truth.

### Preprocess

```powershell
python src\preprocessing.py --input "data\raw\esp32_*.csv" --source-label normal --output data\processed\processed_readings.csv
```

### Create features

```powershell
python src\feature_engineering.py --input data\processed\processed_readings.csv --output data\processed\features.csv
```

### Train model

```powershell
python src\train_model.py --input data\processed\features.csv --compare --contamination 0.03
```

### Run dashboard

```powershell
streamlit run dashboard\app.py
```

Open:

```text
http://localhost:8501
```

### Run live detection

Stop collector first.

```powershell
python src\live_detection.py --port COM9 --warmup-seconds 60
```

### Compile ESP32 sketch

```powershell
& "D:\Ardino setup\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" compile --fqbn esp32:esp32:esp32 "E:\IOT Lab\water leek\arduino\esp32_water_leak_detector"
```

### Upload ESP32 sketch

```powershell
& "D:\Ardino setup\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe" upload --fqbn esp32:esp32:esp32 --port COM9 "E:\IOT Lab\water leek\arduino\esp32_water_leak_detector"
```

If ESP32 COM changed, replace COM9.

### Merge verified labels

```powershell
python src\merge_labels.py --features data\processed\features.csv --labels data\test\labels_template.csv --output data\test\features_labeled.csv
```

### Evaluate verified labels

```powershell
python src\evaluate_model.py --input data\test\features_labeled.csv --model models\isolation_forest.joblib --output models\evaluation.json
```

## 14. Controlled leak labels

Create labels CSV:

```csv
timestamp,ground_truth,is_leak
2026-12-29T17:10:25.691000Z,1,
2026-12-29T17:10:26.691000Z,0,
```

Values:

- `0`: verified normal
- `1`: verified leak

Use either `ground_truth` or `is_leak`, not both.

Only verified labels produce real:

- precision
- recall
- F1
- false-positive rate
- confusion matrix
- detection delay

## 15. No automatic shutoff

No solenoid valve is implemented.

Future solenoid shutoff requires:

- verified leak labels
- validated critical-event rule
- two independent confirmations
- relay driver
- fail-safe power
- manual override
- physical safety review
- controlled shutoff tests

An anomaly is not definite proof of a leak.

## 16. Honest evaluation statement

Current project is complete and working.

Current model:

- trained
- live detection works
- dashboard works
- ESP32 buzzer protocol works
- Arduino sketch compiles
- tests pass

Current limitations:

- real leak accuracy unknown
- real detection delay unknown
- real false-positive rate unknown
- controlled leak labels unavailable
- no automatic solenoid shutoff
- current model should be used for observation/tuning, not final leak proof
