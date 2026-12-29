
#define FLOW_SENSOR_PIN 27
#define BUZZER_PIN 26

volatile unsigned long pulseCount = 0;

float flowRate = 0;
float totalLitres = 0;

unsigned long previousMillis = 0;
unsigned long continuousFlowStart = 0;

const float calibrationFactor = 7.5;
const float minimumFlow = 0.2;
const unsigned long leakTime = 30000;

bool leakDetected = false;

void IRAM_ATTR pulseCounter() {
  pulseCount++;
}

void setup() {
  Serial.begin(115200);

  pinMode(FLOW_SENSOR_PIN, INPUT_PULLUP);
  pinMode(BUZZER_PIN, OUTPUT);

  attachInterrupt(
    digitalPinToInterrupt(FLOW_SENSOR_PIN),
    pulseCounter,
    FALLING
  );

  Serial.println("time_sec,flow_rate,total_litres,leak_status");

  previousMillis = millis();
}

void loop() {

  unsigned long currentMillis = millis();

  if (currentMillis - previousMillis >= 1000) {

    previousMillis = currentMillis;

    noInterrupts();
    unsigned long pulses = pulseCount;
    pulseCount = 0;
    interrupts();

    flowRate = pulses / calibrationFactor;

    totalLitres += flowRate / 60.0;

    if (flowRate > minimumFlow) {

      if (continuousFlowStart == 0) {
        continuousFlowStart = currentMillis;
      }

      if (currentMillis - continuousFlowStart >= leakTime) {
        leakDetected = true;
      }

    } else {
      continuousFlowStart = 0;
      leakDetected = false;
    }

    digitalWrite(BUZZER_PIN, leakDetected ? HIGH : LOW);

    Serial.print(currentMillis / 1000);
    Serial.print(",");

    Serial.print(flowRate, 2);
    Serial.print(",");

    Serial.print(totalLitres, 3);
    Serial.print(",");

    Serial.println(leakDetected ? 1 : 0);
  }
}
