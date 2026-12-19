/************************************************************
  PROJECT: IoT Based Device Failure Prediction Using ML
  CONTROLLER: ESP32 DevKit V1
  IDE: Arduino IDE

  PIN-VERIFIED WIRING (Matches Hardware Schematic):
  1. DHT22   - Temp & Humidity : DATA -> GPIO 4, VCC -> 3.3V
  2. MPU6050 - Accel & Gyro    : SDA -> GPIO 21, SCL -> GPIO 22, VCC -> 3.3V
  3. SW-420  - Vibration       : DO -> GPIO 33, VCC -> 3.3V
  4. ACS712  - Current Sensor  : OUT (10k/20k divider) -> GPIO 34, VCC -> 5V/VIN
  5. TB6612FNG Motor Driver    :
       - PWMA -> GPIO 25
       - AIN1 -> GPIO 26
       - AIN2 -> GPIO 27
       - VCC  -> 3.3V
       - STBY -> 3.3V (hardwired HIGH on 3.3V bus)
       - VM   -> 3V (2xAA via ACS712 IP+ -> IP-)

  COMMUNICATION MODES:
  1. USB Serial: 115200 baud CSV output (plug-and-play with laptop)
  2. Wi-Fi HTTP: JSON POST to Flask server on laptop
************************************************************/

#include <Wire.h>
#include <DHT.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <math.h>
#include <esp_arduino_version.h>

// ========== SENSOR PIN DEFINITIONS ==========
#define DHT_PIN 4
#define DHT_TYPE DHT22

#define SW420_PIN 33    // Schematic: SW-420 DO -> GPIO 33
#define ACS712_PIN 34   // Schematic: ACS712 scaled OUT -> GPIO 34

// I2C pins for MPU6050
#define SDA_PIN 21      // Schematic: I2C SDA -> GPIO 21
#define SCL_PIN 22      // Schematic: I2C SCL -> GPIO 22

// ========== MOTOR DRIVER PINS (TB6612FNG) ==========
// Schematic: STBY is wired directly to 3.3V power bus (no GPIO needed)
#define PWMA 25         // Schematic: GPIO 25 -> PWMA (Speed)
#define AIN1 26         // Schematic: GPIO 26 -> AIN1 (Dir 1)
#define AIN2 27         // Schematic: GPIO 27 -> AIN2 (Dir 2)

// ========== MOTOR BEHAVIOR ==========
// Set true to automatically start the motor after boot calibration
#define AUTO_START_MOTOR true
#define DEFAULT_MOTOR_SPEED 255  // Full 100% duty cycle (needed for 3V 2xAA supply through TB6612FNG)

// ========== PWM SETTINGS ==========
#define PWM_FREQ 1000
#define PWM_RES 8
#define PWM_CHANNEL 0

// ========== ACS712 SETTINGS ==========
// Sensitivity: 5A = 185 mV/A, 20A = 100 mV/A, 30A = 66 mV/A
const float ACS_SENSITIVITY = 185.0;

// Voltage divider: 10K from ACS OUT to GPIO34, 20K from GPIO34 to GND
const float DIVIDER_RATIO = 1.5;

// ========== WIFI & SERVER SETTINGS ==========
#define WIFI_UPLOAD true

// Wi-Fi credentials (hotspot or router)
const char* WIFI_SSID = "vivo T3X 5G";
const char* WIFI_PASSWORD = "12345678";

// Current laptop IP running the Flask server
// If laptop IP changes, update the IP address below:
const char* SERVER_URL = "http://10.215.209.8:5000/sensor";

// ========== OBJECTS ==========
DHT dht(DHT_PIN, DHT_TYPE);
Adafruit_MPU6050 mpu;
bool mpuAvailable = false;
bool mpuRawMode = false;
uint8_t mpuAddr = 0x68;
unsigned long lastMpuRetryTime = 0;

// ========== VARIABLES ==========
// Initialize with safe defaults so initial JSON is never NaN
float temperature = 28.0;
float humidity = 50.0;

float ax = 0.0, ay = 0.0, az = 9.8;
float gx = 0.0, gy = 0.0, gz = 0.0;

float accelerationMagnitude = 9.8;
float gyroscopeMagnitude = 0.0;

float currentValue = 0.0;
float zeroCurrentVoltage = 0.0;

bool vibrationDetected = false;
bool motorRunning = false;
int motorSpeed = DEFAULT_MOTOR_SPEED;

unsigned long previousTime = 0;
unsigned long previousDHTTime = 0;
unsigned long lastWiFiRetryTime = 0;
unsigned long lastHttpBackoffTime = 0;
int consecutiveHttpErrors = 0;

const unsigned long SENSOR_INTERVAL = 500;          // 2 Hz sensor telemetry
const unsigned long DHT_INTERVAL = 2000;            // DHT22 sampling interval (2s)
const unsigned long WIFI_RETRY_INTERVAL = 10000;    // Auto-reconnect every 10s
const unsigned long HTTP_BACKOFF_INTERVAL = 10000;  // Pause HTTP retries for 10s after repeated failures

// ========== MOTOR PWM INITIALIZATION ==========
void setupMotorPWM() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PWMA, PWM_FREQ, PWM_RES);
#else
  ledcSetup(PWM_CHANNEL, PWM_FREQ, PWM_RES);
  ledcAttachPin(PWMA, PWM_CHANNEL);
#endif
}

// ========== MOTOR SPEED CONTROL ==========
void setMotorSpeed(int speedValue) {
  motorSpeed = constrain(speedValue, 0, 255);
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(PWMA, motorSpeed);
#else
  ledcWrite(PWM_CHANNEL, motorSpeed);
#endif
}

// ========== MOTOR START ==========
void startMotor() {
  digitalWrite(AIN1, HIGH);
  digitalWrite(AIN2, LOW);
  int targetSpeed = (motorSpeed > 0) ? motorSpeed : DEFAULT_MOTOR_SPEED;
  // Brief full-duty kick so 3V DC toy motor overcomes static friction
  setMotorSpeed(255);
  delay(120);
  setMotorSpeed(targetSpeed);
  motorRunning = true;
  Serial.println("STATUS: MOTOR STARTED");
}

// ========== MOTOR STOP ==========
void stopMotor() {
  setMotorSpeed(0);
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, LOW);
  motorRunning = false;
  Serial.println("STATUS: MOTOR STOPPED");
}

// ========== ACS712 CALIBRATION ==========
void calibrateCurrentSensor() {
  Serial.println("Calibrating ACS712 current sensor (motor OFF)...");
  stopMotor();
  delay(100);
  long totalVoltage = 0;
  for (int i = 0; i < 200; i++) {
    totalVoltage += analogReadMilliVolts(ACS712_PIN);
    delay(5);
  }
  zeroCurrentVoltage = (totalVoltage / 200.0) * DIVIDER_RATIO;
  Serial.print("ACS712 calibrated zero voltage: ");
  Serial.print(zeroCurrentVoltage);
  Serial.println(" mV");
}

// ========== READ ACS712 CURRENT ==========
void readCurrent() {
  long totalAdc = 0;
  for (int i = 0; i < 20; i++) {
    totalAdc += analogReadMilliVolts(ACS712_PIN);
  }
  float adcVoltage = totalAdc / 20.0;
  float sensorVoltage = adcVoltage * DIVIDER_RATIO;
  float rawCurrent = (sensorVoltage - zeroCurrentVoltage) / ACS_SENSITIVITY;
  // Use magnitude if ACS712 IP+/IP- polarity is reversed
  float absCurrent = fabs(rawCurrent);
  if (!motorRunning && absCurrent < 0.08) {
    currentValue = 0.0;
  } else {
    currentValue = absCurrent;
  }
}

// ========== INIT MPU6050 HELPER (Supports MPU6050 + MPU6500/Clone I2C fallback) ==========
bool initMPU6050() {
  if (mpu.begin(0x68, &Wire) || mpu.begin(0x69, &Wire)) {
    mpuAvailable = true;
    mpuRawMode = false;
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    return true;
  }

  // Raw I2C fallback for clone MPU6050 / MPU6500 modules (WHO_AM_I != 0x68)
  uint8_t addrs[2] = {0x68, 0x69};
  for (int i = 0; i < 2; i++) {
    uint8_t addr = addrs[i];
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      // Wake up sensor (PWR_MGMT_1 = 0x6B -> 0x00)
      Wire.beginTransmission(addr);
      Wire.write(0x6B);
      Wire.write(0x00);
      Wire.endTransmission();
      delay(20);

      // Set Accel +/- 8g (0x1C -> 0x10) and Gyro +/- 500 deg/s (0x1B -> 0x08)
      Wire.beginTransmission(addr);
      Wire.write(0x1C);
      Wire.write(0x10);
      Wire.endTransmission();

      Wire.beginTransmission(addr);
      Wire.write(0x1B);
      Wire.write(0x08);
      Wire.endTransmission();

      mpuAddr = addr;
      mpuAvailable = true;
      mpuRawMode = true;
      Serial.print("STATUS: IMU detected via raw I2C at 0x");
      Serial.println(addr, HEX);
      return true;
    }
  }

  mpuAvailable = false;
  mpuRawMode = false;
  return false;
}

// ========== READ MPU6050 ==========
void readMPU6050() {
  if (!mpuAvailable) {
    if (millis() - lastMpuRetryTime >= 5000) {
      lastMpuRetryTime = millis();
      if (initMPU6050()) {
        Serial.println("STATUS: MPU6050/IMU connected!");
      }
    }
    if (!mpuAvailable) {
      ax = 0.0; ay = 0.0; az = 9.8;
      gx = 0.0; gy = 0.0; gz = 0.0;
      accelerationMagnitude = 9.8;
      gyroscopeMagnitude = 0.0;
      return;
    }
  }

  if (mpuRawMode) {
    Wire.beginTransmission(mpuAddr);
    Wire.write(0x3B);
    if (Wire.endTransmission(false) != 0 || Wire.requestFrom((int)mpuAddr, 14) != 14) {
      mpuAvailable = false;
      return;
    }
    int16_t rawAx = (Wire.read() << 8) | Wire.read();
    int16_t rawAy = (Wire.read() << 8) | Wire.read();
    int16_t rawAz = (Wire.read() << 8) | Wire.read();
    Wire.read(); Wire.read(); // skip temp
    int16_t rawGx = (Wire.read() << 8) | Wire.read();
    int16_t rawGy = (Wire.read() << 8) | Wire.read();
    int16_t rawGz = (Wire.read() << 8) | Wire.read();

    ax = (rawAx / 4096.0f) * 9.80665f;
    ay = (rawAy / 4096.0f) * 9.80665f;
    az = (rawAz / 4096.0f) * 9.80665f;

    const float degToRad = 3.14159265f / 180.0f;
    gx = (rawGx / 65.5f) * degToRad;
    gy = (rawGy / 65.5f) * degToRad;
    gz = (rawGz / 65.5f) * degToRad;
  } else {
    sensors_event_t acceleration;
    sensors_event_t gyroscope;
    sensors_event_t temp;
    mpu.getEvent(&acceleration, &gyroscope, &temp);

    ax = acceleration.acceleration.x;
    ay = acceleration.acceleration.y;
    az = acceleration.acceleration.z;

    gx = gyroscope.gyro.x;
    gy = gyroscope.gyro.y;
    gz = gyroscope.gyro.z;
  }

  accelerationMagnitude = sqrt(ax * ax + ay * ay + az * az);
  gyroscopeMagnitude = sqrt(gx * gx + gy * gy + gz * gz);
}

// ========== READ DHT22 ==========
void readDHT22() {
  float t = dht.readTemperature();
  float h = dht.readHumidity();

  if (!isnan(t) && !isnan(h) && isfinite(t) && isfinite(h) && t > -40 && t < 125 && h >= 0 && h <= 100) {
    temperature = t;
    humidity = h;
  }
}

// ========== READ SW420 ==========
void readVibration() {
  vibrationDetected = (digitalRead(SW420_PIN) == HIGH);
}

// ========== HANDLE COMMAND ==========
void handleCommand(char command) {
  if (command == 'r' || command == 'R') {
    startMotor();
  } else if (command == 's' || command == 'S') {
    stopMotor();
  } else if (command == '+') {
    if (!motorRunning) {
      startMotor();
    } else {
      setMotorSpeed(motorSpeed + 20);
    }
    Serial.print("STATUS: Speed Increased -> ");
    Serial.println(motorSpeed);
  } else if (command == '-') {
    setMotorSpeed(motorSpeed - 20);
    if (motorSpeed == 0) {
      stopMotor();
    }
    Serial.print("STATUS: Speed Decreased -> ");
    Serial.println(motorSpeed);
  }
}

// ========== WIFI CONNECTION ==========
void connectWiFi() {
#if WIFI_UPLOAD
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 8000) {
    delay(500);
    Serial.print(".");
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\nWiFi Connected!");
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
    Serial.print("Target Server: ");
    Serial.println(SERVER_URL);
  } else {
    Serial.println("\nWiFi connection pending. Will auto-retry in background.");
  }
#endif
}

// ========== SERIAL CSV OUTPUT ==========
void sendSerialData() {
  Serial.print(millis());
  Serial.print(",");
  Serial.print(isnan(temperature) ? 28.0 : temperature, 2);
  Serial.print(",");
  Serial.print(isnan(humidity) ? 50.0 : humidity, 2);
  Serial.print(",");
  Serial.print(ax, 3);
  Serial.print(",");
  Serial.print(ay, 3);
  Serial.print(",");
  Serial.print(az, 3);
  Serial.print(",");
  Serial.print(gx, 3);
  Serial.print(",");
  Serial.print(gy, 3);
  Serial.print(",");
  Serial.print(gz, 3);
  Serial.print(",");
  Serial.print(accelerationMagnitude, 3);
  Serial.print(",");
  Serial.print(gyroscopeMagnitude, 3);
  Serial.print(",");
  Serial.print(vibrationDetected ? 1 : 0);
  Serial.print(",");
  Serial.print(currentValue, 3);
  Serial.print(",");
  Serial.print(motorRunning ? 1 : 0);
  Serial.print(",");
  Serial.println(motorSpeed);
}

// ========== WIFI DATA TRANSMISSION ==========
void sendWiFiData() {
#if WIFI_UPLOAD
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }

  if (consecutiveHttpErrors >= 3 && (millis() - lastHttpBackoffTime < HTTP_BACKOFF_INTERVAL)) {
    return;
  }

  WiFiClient client;
  HTTPClient http;
  http.setTimeout(800);

  if (http.begin(client, SERVER_URL)) {
    http.addHeader("Content-Type", "application/json");

    float safeTemp = (!isnan(temperature) && isfinite(temperature)) ? temperature : 28.0;
    float safeHum = (!isnan(humidity) && isfinite(humidity)) ? humidity : 50.0;
    float safeCurr = (!isnan(currentValue) && isfinite(currentValue)) ? currentValue : 0.0;
    float safeAccel = (!isnan(accelerationMagnitude) && isfinite(accelerationMagnitude)) ? accelerationMagnitude : 9.8;
    float safeGyro = (!isnan(gyroscopeMagnitude) && isfinite(gyroscopeMagnitude)) ? gyroscopeMagnitude : 0.0;

    String json = "{";
    json += "\"time_ms\":" + String(millis());
    json += ",\"temperature\":" + String(safeTemp, 2);
    json += ",\"humidity\":" + String(safeHum, 2);
    json += ",\"ax\":" + String(ax, 3);
    json += ",\"ay\":" + String(ay, 3);
    json += ",\"az\":" + String(az, 3);
    json += ",\"gx\":" + String(gx, 3);
    json += ",\"gy\":" + String(gy, 3);
    json += ",\"gz\":" + String(gz, 3);
    json += ",\"acceleration\":" + String(safeAccel, 3);
    json += ",\"gyroscope\":" + String(safeGyro, 3);
    json += ",\"vibration\":" + String(vibrationDetected ? 1 : 0);
    json += ",\"current\":" + String(safeCurr, 3);
    json += ",\"motor_running\":" + String(motorRunning ? 1 : 0);
    json += ",\"motor_speed\":" + String(motorSpeed);
    json += "}";

    int responseCode = http.POST(json);

    if (responseCode > 0) {
      consecutiveHttpErrors = 0;
      String resp = http.getString();
      if (resp.indexOf("\"command\":\"r\"") >= 0) handleCommand('r');
      else if (resp.indexOf("\"command\":\"s\"") >= 0) handleCommand('s');
      else if (resp.indexOf("\"command\":\"+\"") >= 0) handleCommand('+');
      else if (resp.indexOf("\"command\":\"-\"") >= 0) handleCommand('-');
    } else {
      consecutiveHttpErrors++;
      lastHttpBackoffTime = millis();
      Serial.print("HTTP Error: ");
      Serial.print(responseCode);
      Serial.print(" (");
      Serial.print(HTTPClient::errorToString(responseCode));
      Serial.println(") - check Laptop IP & Firewall");
    }

    http.end();
  }
#endif
}

// ========== SETUP ==========
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("==================================================");
  Serial.println(" IoT MOTOR FAILURE PREDICTION — EDGE AI SYSTEM");
  Serial.println("==================================================");

  // Initialize motor pins (TB6612FNG: PWMA=25, AIN1=26, AIN2=27, STBY=3.3V)
  pinMode(AIN1, OUTPUT);
  pinMode(AIN2, OUTPUT);
  digitalWrite(AIN1, LOW);
  digitalWrite(AIN2, LOW);

  setupMotorPWM();
  setMotorSpeed(0);

  // Initialize vibration sensor (SW-420 DO -> GPIO 33)
  pinMode(SW420_PIN, INPUT);

  // Initialize ACS712 ADC (GPIO 34)
  analogReadResolution(12);
  analogSetPinAttenuation(ACS712_PIN, ADC_11db);

  // Initialize DHT22 (GPIO 4)
  dht.begin();
  Serial.println("DHT22 initialized on GPIO 4.");

  // Initialize MPU6050 (SDA 21, SCL 22)
  Wire.begin(SDA_PIN, SCL_PIN);
  if (initMPU6050()) {
    Serial.println("MPU6050 initialized successfully (SDA 21, SCL 22).");
  } else {
    Serial.println("WARNING: MPU6050 not detected at 0x68/0x69! Check SDA(21), SCL(22), VCC(3V3), GND.");
  }

  // Calibrate current sensor with motor OFF
  calibrateCurrentSensor();

  // Connect WiFi
  connectWiFi();

  // Print CSV Telemetry header for Serial USB Logger
  Serial.println("time_ms,temperature,humidity,ax,ay,az,gx,gy,gz,acceleration,gyroscope,vibration,current,motor_running,motor_speed");

  // Auto-start motor after calibration so hardware runs immediately on boot
#if AUTO_START_MOTOR
  motorSpeed = DEFAULT_MOTOR_SPEED;
  startMotor();
#endif

  Serial.println("System Ready!");
  Serial.println("Send serial commands: 'r'=Start motor, 's'=Stop motor, '+'=Faster, '-'=Slower");
}

// ========== MAIN LOOP ==========
void loop() {
  // 1. Handle commands from Serial
  while (Serial.available()) {
    char command = Serial.read();
    handleCommand(command);
  }

  unsigned long currentTime = millis();

  // 2. Wi-Fi Auto-Reconnect Check
#if WIFI_UPLOAD
  if (WiFi.status() != WL_CONNECTED && (currentTime - lastWiFiRetryTime >= WIFI_RETRY_INTERVAL)) {
    lastWiFiRetryTime = currentTime;
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
#endif

  // 3. DHT22 reading every 2 seconds
  if (currentTime - previousDHTTime >= DHT_INTERVAL) {
    previousDHTTime = currentTime;
    readDHT22();
  }

  // 4. MPU6050, Vibration, Current, and Telemetry every 500 ms
  if (currentTime - previousTime >= SENSOR_INTERVAL) {
    previousTime = currentTime;

    readMPU6050();
    readVibration();
    readCurrent();

    // Stream CSV over USB Serial
    sendSerialData();

    // Send HTTP JSON over Wi-Fi
    sendWiFiData();
  }
}
