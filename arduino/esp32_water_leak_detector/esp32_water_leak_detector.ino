#include <Arduino.h>

const int FLOW_SENSOR_PIN = 25;
const int BUZZER_PIN = 26;
const float PULSES_PER_LITRE = 450.0;
const float ACTIVE_FLOW_THRESHOLD = 0.05;
const float HIGH_FLOW_THRESHOLD = 25.0;
const unsigned long PYTHON_TIMEOUT_MS = 15000;
const unsigned long COMMAND_COOLDOWN_MS = 30000;
const unsigned long WARNING_BUZZER_COOLDOWN_MS = 30000;
const unsigned long LEAK_BUZZER_COOLDOWN_MS = 10000;

volatile unsigned long pulseCount = 0;
unsigned long lastMeasurementMs = 0;
unsigned long lastCsvMs = 0;
unsigned long lastPythonHeartbeatMs = 0;
unsigned long lastCommandMs = 0;
unsigned long lastBuzzerMs = 0;
unsigned long lastBuzzerToggleMs = 0;

float totalLitres = 0.0;
float flowRate = 0.0;
float continuousDuration = 0.0;
float fallbackDuration = 0.0;
int ruleStatus = 0;
bool buzzerOn = false;

String currentState = "NORMAL";
String pendingState = "NORMAL";
int pendingCount = 0;
bool pythonConnected = false;

void IRAM_ATTR onFlowPulse() {
  pulseCount++;
}

void setBuzzer(bool on) {
  digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
  buzzerOn = on;
}

void applyStateHysteresis(String requestedState) {
  int required = requestedState == "NORMAL" ? 3 : 2;
  if (requestedState == currentState) {
    pendingState = requestedState;
    pendingCount = 0;
    return;
  }
  if (requestedState == pendingState) {
    pendingCount++;
  } else {
    pendingState = requestedState;
    pendingCount = 1;
  }
  if (pendingCount >= required) {
    currentState = requestedState;
    pendingState = requestedState;
    pendingCount = 0;
  }
}

void applyPythonCommand(String line) {
  if (!line.startsWith("ALERT,")) {
    return;
  }
  int firstComma = line.indexOf(',');
  int secondComma = line.indexOf(',', firstComma + 1);
  int thirdComma = line.indexOf(',', secondComma + 1);
  int fourthComma = line.indexOf(',', thirdComma + 1);
  int fifthComma = line.indexOf(',', fourthComma + 1);
  if (firstComma < 0 || secondComma < 0 || thirdComma < 0 ||
      fourthComma < 0 || fifthComma < 0) {
    return;
  }
  String state = line.substring(firstComma + 1, secondComma);
  state.trim();
  if (state != "NORMAL" && state != "WARNING" &&
      state != "LEAK_DETECTED" && state != "CRITICAL") {
    return;
  }
  // ML prediction and score are received here as protocol fields.
  // The ESP32 uses the confirmed state/level for buzzer control.
  lastPythonHeartbeatMs = millis();
  pythonConnected = true;
  lastCommandMs = millis();
  applyStateHysteresis(state);
}

void processSerialCommands() {
  while (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line == "HEARTBEAT") {
      lastPythonHeartbeatMs = millis();
      pythonConnected = true;
      continue;
    }
    if (line.startsWith("ALERT,")) {
      applyPythonCommand(line);
    }
  }
}

String fallbackState() {
  unsigned long now = millis();
  if (now - lastPythonHeartbeatMs < PYTHON_TIMEOUT_MS) {
    return currentState;
  }
  pythonConnected = false;

  if (flowRate <= 1.0 && flowRate > ACTIVE_FLOW_THRESHOLD &&
      continuousDuration >= 600.0) {
    return "CRITICAL";
  }
  if (ruleStatus > 0 && continuousDuration >= 600.0) {
    return "CRITICAL";
  }
  if (flowRate >= HIGH_FLOW_THRESHOLD &&
      continuousDuration >= 300.0) {
    return "CRITICAL";
  }

  if (flowRate <= 1.0 && flowRate > ACTIVE_FLOW_THRESHOLD &&
      continuousDuration >= 300.0) {
    return "LEAK_DETECTED";
  }
  if (ruleStatus > 0 && continuousDuration >= 300.0) {
    return "LEAK_DETECTED";
  }
  if (flowRate >= HIGH_FLOW_THRESHOLD &&
      continuousDuration >= 60.0) {
    return "LEAK_DETECTED";
  }

  if (flowRate >= HIGH_FLOW_THRESHOLD &&
      continuousDuration >= 30.0) {
    return "WARNING";
  }
  return "NORMAL";
}

void updateFallbackState() {
  if (pythonConnected && millis() - lastPythonHeartbeatMs < PYTHON_TIMEOUT_MS) {
    return;
  }
  String state = fallbackState();
  applyStateHysteresis(state);
}

void updateBuzzer() {
  unsigned long now = millis();
  if (currentState == "NORMAL") {
    setBuzzer(false);
    return;
  }

  if (currentState == "WARNING") {
    // Warning is visual/dashboard-only. It does not buzz for short normal tap
    // or bucket-filling bursts. The Python warning state is still received.
    setBuzzer(false);
    return;
  }

  if (currentState == "LEAK_DETECTED") {
    if (now - lastBuzzerMs >= LEAK_BUZZER_COOLDOWN_MS) {
      lastBuzzerMs = now;
      lastBuzzerToggleMs = now;
      setBuzzer(true);
    }
    if (buzzerOn && now - lastBuzzerToggleMs >= 120) {
      setBuzzer(false);
      lastBuzzerToggleMs = now;
    }
    if (!buzzerOn && now - lastBuzzerToggleMs >= 220) {
      setBuzzer(true);
      lastBuzzerToggleMs = now;
    }
    if (buzzerOn && now - lastBuzzerToggleMs >= 120) {
      setBuzzer(false);
      lastBuzzerToggleMs = now;
    }
    return;
  }

  if (currentState == "CRITICAL") {
    if (now - lastBuzzerToggleMs >= 100) {
      setBuzzer(!buzzerOn);
      lastBuzzerToggleMs = now;
    }
  }
}

void updateFlowMeasurement() {
  unsigned long now = millis();
  if (lastMeasurementMs == 0) {
    lastMeasurementMs = now;
    return;
  }
  float dtSeconds = (now - lastMeasurementMs) / 1000.0;
  if (dtSeconds <= 0) {
    return;
  }

  noInterrupts();
  unsigned long pulses = pulseCount;
  pulseCount = 0;
  interrupts();

  flowRate = (pulses / PULSES_PER_LITRE) * 60.0 / dtSeconds;
  totalLitres += pulses / PULSES_PER_LITRE;

  if (flowRate > ACTIVE_FLOW_THRESHOLD) {
    continuousDuration += dtSeconds;
  } else {
    continuousDuration = 0.0;
  }

  ruleStatus = (flowRate > ACTIVE_FLOW_THRESHOLD &&
                continuousDuration >= 60.0) ? 1 : 0;
  lastMeasurementMs = now;
}

void setup() {
  Serial.begin(115200);
  pinMode(FLOW_SENSOR_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  attachInterrupt(digitalPinToInterrupt(FLOW_SENSOR_PIN), onFlowPulse, FALLING);
  lastMeasurementMs = millis();
  lastCsvMs = millis();
  lastPythonHeartbeatMs = millis();
  lastBuzzerMs = millis();
  lastBuzzerToggleMs = millis();
}

void loop() {
  processSerialCommands();
  updateFlowMeasurement();
  updateFallbackState();
  updateBuzzer();

  unsigned long now = millis();
  if (now - lastCsvMs >= 1000) {
    float timeSec = now / 1000.0;
    Serial.printf(
      "%.3f,%.2f,%.3f,%d\n",
      timeSec,
      flowRate,
      totalLitres,
      ruleStatus
    );
    lastCsvMs = now;
  }
}
