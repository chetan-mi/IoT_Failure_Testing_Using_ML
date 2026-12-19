# ESP32 Motor Failure Monitoring & Edge AI Predictive Maintenance

An IoT and Machine Learning-based predictive maintenance system for real-time motor health monitoring, fault diagnosis, and early failure detection using ESP32 and Edge AI.

---

## 1. Project Information

**Project Title:** ESP32 Motor Failure Monitoring & Edge AI Predictive Maintenance

**Project Domain:** Internet of Things (IoT), Machine Learning, Embedded Systems, and Predictive Maintenance

**Project Duration:** October 2026 – January 2027

## 2. Project Team Members

| Sl. No. | Name | USN |
|---|---|---|
| 1 | Chetan M Irtikoppa | 1BM26SCS10 |
| 2 | Manthesh C | 1BM26SCS16 |
| 3 | NK Deepika | 1BM26SCS19 |

## 3. Project Guide

- **Guide Name:** Dr. Umadevi V
- **Designation:** Associate Professor
- **Department:** Computer Science and Engineering

## 4. College Affiliation

Postgraduate, 1th Semester  
Department of Computer Science and Engineering  
B.M.S. College of Engineering  
P.O. Box No. 1908, Bull Temple Road,  
Bengaluru, Karnataka – 560019, India.

---

## 5. Project Abstract

Motor failures can cause unexpected downtime, increased maintenance costs, and reduced industrial productivity. Traditional maintenance approaches often depend on periodic inspections or manual monitoring, which may fail to identify early signs of motor faults.

This project presents an IoT and Machine Learning-based motor failure monitoring and predictive maintenance system using an ESP32 microcontroller and multiple sensors.

The system continuously collects motor operating parameters such as temperature, humidity, vibration, acceleration, gyroscope readings, and current consumption. The collected sensor data is transmitted to a Python Flask-based monitoring dashboard through Wi-Fi or USB Serial communication.

A Random Forest Machine Learning classifier analyzes the sensor readings and identifies motor operating conditions, including NORMAL, BEARING_FAULT, OVERLOAD, and MOTOR_OFF.

The dashboard provides real-time visualization, fault diagnosis, historical data storage, and motor control functionality. The system also supports simulation mode and model retraining using collected sensor data.

## 6. Project Objectives

1. Develop a real-time motor health monitoring system using ESP32.
2. Collect motor operating parameters through sensors.
3. Detect motor abnormalities using Machine Learning.
4. Identify bearing faults, overload conditions, and motor-off states.
5. Develop an interactive dashboard for real-time monitoring.
6. Evaluate system performance using deployment metrics.
7. Reduce unexpected motor failures through early fault detection.

## 7. System Architecture

The proposed system consists of four major components:

1. **Sensor Layer:** Collects motor temperature, humidity, vibration, acceleration, gyroscope, and current readings.
2. **Communication Layer:** Transfers sensor data through Wi-Fi HTTP or USB Serial communication.
3. **Machine Learning Layer:** Processes sensor readings using a trained Random Forest classifier.
4. **Application Layer:** Displays real-time motor health, predictions, graphs, and historical information through a Flask web dashboard.

### System Workflow

ESP32 Sensors → Data Acquisition → Wi-Fi / USB Serial → Python Flask Server → Machine Learning Model → Fault Classification → Monitoring Dashboard

[Insert system architecture diagram here.]

## 8. Hardware and Software Requirements

### Hardware Components
- ESP32 Development Board
- MPU6050 Accelerometer and Gyroscope Sensor
- DHT22 Temperature and Humidity Sensor
- SW-420 Vibration Sensor
- Motor and motor driver
- Current sensing module
- USB Data Cable
- Laptop / Computer

### Software and Technologies
- Python
- Flask
- Scikit-learn
- Pandas and NumPy
- SQLite Database
- HTML, CSS, JavaScript
- Arduino IDE
- ESP32 Arduino Framework
- Random Forest Classifier
- Joblib
- PySerial

## 9. Machine Learning Implementation

A Random Forest Classification model is used to identify motor operating conditions based on sensor readings.

### Fault Classification Categories

| Class | Description |
|---|---|
| NORMAL | Motor operating under normal conditions |
| BEARING_FAULT | Abnormal vibration indicating a possible bearing fault |
| OVERLOAD | Excessive current and temperature |
| MOTOR_OFF | Motor is switched off |

The project includes a generated dataset containing 1,300 balanced training samples across four operating conditions.

The trained model is stored at:

`models/failure_model.joblib`

The system also supports:
- Supervised model retraining.
- Isolation Forest-based anomaly detection.
- Real-time predictions.
- Historical sensor data collection.

**Note:** The current reported 100% test accuracy is based on the generated dataset. Independent testing using real motor fault data is required to establish real-world model accuracy.

## 10. Performance Evaluation and Deployment Metrics

The system will be evaluated using the following deployment metrics.

### Metric 1: Latency

**Objective:** Measure the time required to process sensor data and generate a motor fault prediction.

Measurement procedure:
1. Send sensor readings to the Flask application.
2. Record the request start time.
3. Record the prediction completion time.
4. Calculate the response latency.
5. Repeat the experiment and calculate average latency.

Formula:

Average Latency = Total Response Time / Number of Requests

**Measured Result:** [Enter actual measured latency in milliseconds]

### Metric 2: Memory Usage

**Objective:** Measure the memory consumed by the Python application and Machine Learning model during execution.

Measurement procedure:
1. Start the Flask application.
2. Record baseline memory usage.
3. Send continuous sensor readings.
4. Measure peak memory consumption.
5. Record the results.

**Measured Result:** [Enter actual memory usage in MB]

### Performance Evaluation Table

| Metric | Measurement | Result |
|---|---|---|
| Latency | Average response time | [ ] ms |
| Memory Usage | Peak RAM consumption | [ ] MB |
| Throughput (Optional) | Requests processed per second | [ ] requests/sec |

All performance values will be measured during actual execution and documented with test conditions.

## 11. Real-World Testing and Demonstration

The system will be tested under representative motor operating conditions.

| Test Scenario | Expected System Behaviour |
|---|---|
| Normal Motor Operation | Identifies NORMAL condition |
| Bearing Fault Simulation | Detects abnormal vibration |
| Motor Overload | Identifies excessive current and temperature |
| Motor Switched Off | Identifies MOTOR_OFF condition |
| Sensor Disconnection | Continues operation with diagnostic warnings or fallback handling |
| Communication Failure | Allows USB Serial mode as an alternative to Wi-Fi |

The dashboard also supports simulation mode to demonstrate the fault detection pipeline without physical motor hardware.

## 12. Problems Identified and Improvements Implemented

The following issues were identified and addressed during development:

1. **Wi-Fi IP Address Mismatch:** Updated the ESP32 server URL and added automatic local IP discovery.
2. **Windows Firewall Restrictions:** Added USB Serial communication as an alternative to Wi-Fi HTTP communication.
3. **MPU6050 Initialization Freeze:** Replaced blocking failure handling with non-blocking diagnostic warnings and fallback operation.
4. **Invalid NaN Sensor Values:** Added finite-value checks and safe telemetry handling before JSON transmission.
5. **Serial Port Access Conflict:** Added dashboard-based USB Serial connection status and communication support.
6. **Missing Machine Learning Model:** Generated a training dataset and trained a Random Forest classifier for four motor operating conditions.

## 13. Project Setup and Execution

### Prerequisites
- Python installed on your laptop.
- Arduino IDE installed.
- ESP32 board support installed.
- Required Python packages installed.

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Start the Dashboard

```bash
python app.py
```

### Step 3: Open the Dashboard

Open the browser and navigate to:

`http://127.0.0.1:5000`

### Step 4: Connect ESP32

Choose one of the following communication methods:

**Method A: USB Serial**
1. Connect ESP32 to the laptop.
2. Close Arduino IDE Serial Monitor.
3. Select the appropriate COM port in the dashboard.
4. Click Connect USB.
5. Observe live sensor readings and predictions.

**Method B: Wi-Fi HTTP**
1. Connect ESP32 and laptop to the same Wi-Fi or hotspot network.
2. Configure the correct server IP address in the Arduino sketch.
3. Upload the firmware to ESP32.
4. Start the Flask application.
5. Observe real-time telemetry on the dashboard.

## 14. Project Repository Structure

```text
esp32_motor_failure_ml_project/
│
├── app.py
├── requirements.txt
├── generate_dataset.py
├── train_model.py
├── test_app.py
├── README.md
├── index.html
│
├── data/
│   ├── labeled_data.csv
│   ├── readings.db
│   └── sensor_data.csv
│
├── models/
│   └── failure_model.joblib
│
├── sketch_nov17a/
│   └── sketch_nov17a.ino
│
├── static/
│   ├── app.js
│   └── style.css
│
├── templates/
│   └── index.html
│
├── screenshots/
│
└── results/
    └── performance_results.csv
```

## 15. Project Demonstration

**Live Demonstration:** [Insert deployed application URL or demonstration instructions]

**Demo Video:** [Insert YouTube or Google Drive video URL]

**GitHub Repository:** https://github.com/chetan-mi/IoT_Failure_Testing_Using_ML

**GitHub Pages Website:** https://chetan-mi.github.io/IoT_Failure_Testing_Using_ML/

## 16. Expected Outcomes

- Real-time monitoring of motor operating parameters.
- Automated identification of motor operating conditions.
- Early indication of possible motor faults.
- Visualization of motor health through an interactive dashboard.
- Historical sensor data storage and analysis.
- Performance evaluation under representative operating conditions.
- Reduced dependence on manual motor inspection.

## 17. Conclusion

The ESP32 Motor Failure Monitoring and Edge AI Predictive Maintenance system integrates IoT-based sensor monitoring with Machine Learning-based fault classification to support predictive maintenance.

By combining ESP32 sensor acquisition, Wi-Fi and USB Serial communication, Random Forest classification, and a real-time Flask dashboard, the proposed system provides a practical platform for monitoring motor health and identifying abnormal operating conditions.

The project demonstrates the potential of IoT and Machine Learning technologies in improving industrial equipment monitoring and maintenance.

---

**Department of Computer Science and Engineering**  
**B.M.S. College of Engineering, Bengaluru**  
**Academic Year: 2026–2027**
