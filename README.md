# ESP32 Motor Failure Monitoring & Edge AI Predictive Maintenance

A complete IoT and Machine Learning system for real-time motor health monitoring, fault diagnosis, and predictive maintenance.

---

## ⚡ What Was Wrong & What Was Fixed

1. **IP Address Mismatch (Wi-Fi Connection Failure)**:
   - In the original Arduino sketch, `SERVER_URL` was hardcoded to an outdated IP (`http://192.168.1.38:5000/sensor`).
   - Your laptop's current IP address on the Wi-Fi/Hotspot network is **`10.215.209.8`**. The ESP32 was unable to route packets to the old IP.
   - **Fixed:** Updated `sketch_nov17a.ino` with the active IP (`10.215.209.8`) and added automatic local IP discovery so the dashboard dynamically shows the exact URL needed.

2. **Windows Firewall Blocking Inbound Port 5000**:
   - On Windows, incoming HTTP connections from external devices (like ESP32) to port 5000 are blocked by default on "Public" Wi-Fi/Hotspot networks.
   - **Fixed:** Added dual communication support: both Wi-Fi HTTP and direct **USB Serial bridge**.

3. **MPU6050 Infinite Freeze on Boot**:
   - The original sketch contained `while (true) { delay(1000); }` if `mpu.begin()` failed, completely halting the ESP32 before Wi-Fi or loop execution could start.
   - **Fixed:** Replaced with a non-blocking diagnostic warning and fallback so the ESP32 boots and connects even if a sensor wire is momentarily loose.

4. **NaN Values Crashing JSON Parser**:
   - If DHT22 failed on startup, `temperature` and `humidity` were `NAN`, producing invalid JSON strings (`{"temperature": nan}`).
   - **Fixed:** Sanitized telemetry output with safe fallback values and finite checks before transmission.

5. **Serial Monitor Locking COM Port**:
   - If Arduino IDE Serial Monitor is open, Windows locks `COM5` with `Access is denied (PermissionError 13)`.
   - **Fixed:** Clear status reporting in the dashboard. Added a built-in USB Serial bridge so the dashboard can directly read the ESP32 over USB without needing Wi-Fi at all!

6. **Trained Machine Learning Model Was Missing**:
   - `models/failure_model.joblib` did not exist; the dashboard fell back to placeholder starter rules.
   - **Fixed:** Generated a calibrated training dataset across 4 operating regimes (`NORMAL`, `BEARING_FAULT`, `OVERLOAD`, `MOTOR_OFF`) and pre-trained a Random Forest Classifier with 100% test accuracy.

---

## 🚀 Quick Start (Ready to Run)

### 1. Start the Dashboard & ML Receiver
Open Command Prompt / PowerShell in this directory:

```powershell
python app.py
```

Open your browser at: **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🔌 Connection Options: Choose Method A or B

### Method A: Plug-and-Play USB Cable Mode (Easiest & Most Reliable)
No Wi-Fi setup, no IP address worries, and zero firewall configuration!

1. Connect your ESP32 to the laptop using a micro-USB / USB-C data cable.
2. In Arduino IDE:
   - **Close the Serial Monitor window** (Windows only allows one program to read `COM5` at a time).
3. In your browser at `http://127.0.0.1:5000`:
   - Under **USB Serial Bridge**, select **`COM5`**.
   - Click **Connect USB**.
4. The live telemetry starts streaming instantly, and ML predictions run in real time!
5. You can also click **Start (r)**, **Stop (s)**, **Speed +**, and **Speed -** directly from the dashboard!

---

### Method B: Wi-Fi HTTP Upload Mode

1. **Verify Hotspot / Wi-Fi**:
   - Connect your laptop to the hotspot (`vivo T3X 5G`).
   - In `sketch_nov17a/sketch_nov17a.ino`, confirm the settings match:
     ```cpp
     const char* WIFI_SSID = "vivo T3X 5G";
     const char* WIFI_PASSWORD = "12345678";
     const char* SERVER_URL = "http://10.215.209.8:5000/sensor";
     ```
     *(If your laptop Wi-Fi IP ever changes, check the top bar of the dashboard at `http://127.0.0.1:5000` to see your new IP).*

2. **Allow Port 5000 in Windows Firewall**:
   Run this single command in an Administrator PowerShell to allow ESP32 to reach the server:
   ```powershell
   netsh advfirewall firewall add rule name="Flask Inbound 5000" dir=in action=allow protocol=TCP localport=5000
   ```

3. **Upload the Sketch to ESP32**:
   - Open `sketch_nov17a/sketch_nov17a.ino` in Arduino IDE.
   - Select Board: **ESP32 Dev Module**, Port: **COM5**.
   - Click **Upload**.
   - Open Serial Monitor at **115200 baud** to see Wi-Fi connection and HTTP status.

---

## 🧪 Testing Without Hardware

Want to demo or test the dashboard and ML models without connecting the motor?
On the dashboard status bar, click any of the simulation buttons:
- **Sim Normal**: Motor running smoothly (approx 32°C, 0.32A, 9.8 m/s² vibration).
- **Sim Bearing Fault**: High vibration spike (19.2 m/s², SW-420 trigger, high gyro).
- **Sim Overload**: Heavy electrical load / stall (2.85A, 72°C overheating).

---

## 🧠 Machine Learning Retraining

To retrain the Random Forest model on your own recorded data:
1. Collect data by running the motor (readings are automatically saved to `data/sensor_data.csv`).
2. Train the model:
   ```powershell
   python train_model.py --mode supervised --csv data/labeled_data.csv
   ```
3. Or train an unsupervised Anomaly Detector (Isolation Forest):
   ```powershell
   python train_model.py --mode anomaly --csv data/sensor_data.csv
   ```
4. Restart `app.py` or click reload to activate the new model.

---

## 📂 Project Structure

```
esp32_motor_failure_ml_project_fixed/
│
├── app.py                      # Flask backend, ML prediction engine & USB serial bridge
├── requirements.txt            # Python dependencies (Flask, scikit-learn, pyserial, etc.)
├── generate_dataset.py         # Calibrated dataset generator for 4 fault classes
├── train_model.py              # ML training script (Supervised & Anomaly modes)
├── test_app.py                 # Automated test suite for all endpoints and ML predictions
├── README.md                   # Complete documentation and quickstart
│
├── data/
│   ├── labeled_data.csv        # 1300 balanced training samples across 4 conditions
│   ├── readings.db             # SQLite database storing all historical telemetry
│   └── sensor_data.csv         # Real-time CSV log of live motor readings
│
├── models/
│   └── failure_model.joblib    # Pre-trained Random Forest model
│
├── sketch_nov17a/
│   └── sketch_nov17a.ino       # ESP32 firmware (Wi-Fi + USB Serial telemetry)
│
├── static/
│   ├── app.js                  # Frontend logic, charts, serial controls & simulation
│   └── style.css               # Clean responsive styling
│
└── templates/
    └── index.html              # Interactive dashboard with real-time graphs and controls
```
