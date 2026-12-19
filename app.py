import csv, json, sqlite3, threading, socket, time
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone
from collections import deque
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template, send_file

try:
    import serial
    import serial.tools.list_ports
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

DB = DATA / "readings.db"
CSV = DATA / "sensor_data.csv"
MODEL = MODELS / "failure_model.joblib"

app = Flask(__name__)
lock = threading.Lock()

FEATURES = [
    "temperature", "humidity", "ax", "ay", "az",
    "gx", "gy", "gz", "acceleration", "gyroscope",
    "vibration", "current", "motor_running", "motor_speed"
]
FIELDS = ["timestamp", "device_time_ms"] + FEATURES + ["prediction", "prediction_type", "anomaly_score"]

latest = {}
latest_predictive = {}
history = deque(maxlen=300)
last_seen = None
last_seen_epoch = 0.0

model = None
anomaly_model = None
current_baseline = None
model_classes = []
model_metrics = {}
dataset_source = "Not loaded"
model_type = "rules"
model_message = "No trained model loaded. Using provisional starter rules."

# Serial bridge state
serial_port_name = None
serial_baud = 115200
serial_thread = None
serial_running = False
serial_status = "Disconnected"
serial_conn = None
pending_wifi_commands = deque(maxlen=10)


def get_local_ip():
    """Discover the local IP address of the machine connected to Wi-Fi/LAN."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        if ip and not ip.startswith('127.'):
            return ip
    except Exception:
        pass
    finally:
        s.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith('127.'):
                return ip
    except Exception:
        pass
    return '127.0.0.1'


def db():
    c = sqlite3.connect(DB, timeout=10)
    c.row_factory = sqlite3.Row
    return c


def init():
    global latest, last_seen, latest_predictive
    with closing(db()) as c, c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS readings(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                payload TEXT,
                prediction TEXT,
                prediction_type TEXT,
                anomaly_score REAL
            )
        """)
        rows = c.execute(
            "SELECT timestamp,payload,prediction,prediction_type,anomaly_score FROM readings ORDER BY id DESC LIMIT 100"
        ).fetchall()
    if rows:
        history.clear()
        for q in reversed(rows):
            r = json.loads(q["payload"])
            r.update(
                timestamp=q["timestamp"],
                prediction=q["prediction"],
                prediction_type=q["prediction_type"],
                anomaly_score=q["anomaly_score"],
            )
            history.append(r)
        latest = history[-1]
        last_seen = latest["timestamp"]
        latest_predictive = compute_predictive_metrics(latest, list(history)[-30:])
    if not CSV.exists():
        with CSV.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()


def num(d, k, default=0):
    try:
        v = float(d.get(k, default))
        return v if np.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def compute_expected_current(r):
    if not r.get("motor_running"):
        return 0.0
    speed = float(r.get("motor_speed", 0))
    if current_baseline is not None:
        try:
            pred_c = float(current_baseline.predict(pd.DataFrame([[speed]], columns=["motor_speed"]))[0])
            return max(0.0, round(pred_c, 3))
        except Exception:
            pass
    return round(0.028 + 0.00034 * speed, 3) if speed > 0 else 0.0


def compute_predictive_metrics(r, window_rows=None):
    """Compute fault probabilities, health score, failure risk, and rolling trend forecast."""
    x = pd.DataFrame([[r[k] for k in FEATURES]], columns=FEATURES)
    probs = {}
    pred_label = str(r.get("prediction", "NORMAL"))

    if model is not None and model_type == "supervised":
        try:
            pred_label = str(model.predict(x)[0])
            if hasattr(model, "predict_proba"):
                p_arr = model.predict_proba(x)[0]
                classes = list(model.named_steps["model"].classes_) if hasattr(model, "named_steps") else model_classes
                probs = {str(cls): round(float(val), 4) for cls, val in zip(classes, p_arr)}
        except Exception:
            pass

    iso_anomaly = False
    iso_score = None
    if anomaly_model is not None and r.get("motor_running"):
        try:
            iso_pred = int(anomaly_model.predict(x)[0])
            iso_score = round(float(anomaly_model.decision_function(x)[0]), 4)
            iso_anomaly = (iso_pred == -1)
        except Exception:
            pass

    expected_curr = compute_expected_current(r)
    actual_curr = float(r.get("current", 0.0))
    curr_diff = round(actual_curr - expected_curr, 3)

    # Rolling window trends (last ~30 samples = ~15 seconds)
    win = (window_rows or [])[-30:]
    temp_slope_per_min = 0.0
    vib_rate = 0.0
    if len(win) >= 6:
        temps = np.array([float(w.get("temperature", 26.0)) for w in win], dtype=float)
        idx = np.arange(len(temps), dtype=float)
        # Assuming ~0.5 s per sample => 120 samples/min
        slope_per_sample = float(np.polyfit(idx, temps, 1)[0])
        temp_slope_per_min = round(slope_per_sample * 120.0, 2)
        vibs = [int(w.get("vibration", 0)) for w in win]
        vib_rate = round(100.0 * sum(vibs) / len(vibs), 1)

    if not r.get("motor_running"):
        health_score = 100.0
        failure_risk = 0.0
        forecast_status = "Motor Standby (OFF)"
        forecast_detail = "Motor is idle. Predictive monitoring active on sensor baselines."
    else:
        p_normal = probs.get("NORMAL", 1.0 if pred_label == "NORMAL" else 0.0)
        p_early = probs.get("EARLY_WARNING", 0.0)
        p_fault = probs.get("OVERLOAD", 0.0) + probs.get("BEARING_FAULT", 0.0) + probs.get("OVERHEATING", 0.0)

        # Base health from ML probabilities (NORMAL = 100%, EARLY_WARNING = ~62%, FAULT = <30%)
        health = 100.0 * p_normal + 62.0 * p_early + 10.0 * p_fault
        if iso_anomaly and pred_label == "NORMAL":
            health = min(health, 74.0)
        if temp_slope_per_min >= 2.0:
            health -= min(18.0, (temp_slope_per_min - 1.5) * 4.0)
        if expected_curr > 0.03 and actual_curr > expected_curr * 1.8:
            health -= min(25.0, (actual_curr / expected_curr - 1.5) * 15.0)

        health_score = round(float(np.clip(health, 0.0, 100.0)), 1)
        failure_risk = round(100.0 - health_score, 1)

        if pred_label == "OVERLOAD":
            forecast_status = "Critical: Overload / Stall Risk"
            forecast_detail = f"Current ({actual_curr:.3f} A) far exceeds expected baseline ({expected_curr:.3f} A) for PWM {r.get('motor_speed')}."
        elif pred_label == "BEARING_FAULT":
            forecast_status = "Critical: Mechanical / Bearing Fault"
            forecast_detail = f"Elevated vibration/acceleration ({r.get('acceleration', 9.8):.2f} m/s², vib rate {vib_rate:.0f}%)."
        elif pred_label == "OVERHEATING":
            forecast_status = "Critical: Thermal Overheating Risk"
            forecast_detail = f"High motor temperature ({r.get('temperature'):.1f} °C, trend {temp_slope_per_min:+.1f} °C/min)."
        elif pred_label == "EARLY_WARNING":
            forecast_status = "Early Warning: Pre-Failure Degradation"
            forecast_detail = f"Creeping electrical/thermal stress detected before failure (Risk {failure_risk:.0f}%)."
        elif temp_slope_per_min >= 2.0:
            forecast_status = "Trend Alert: Temperature Rising"
            forecast_detail = f"Temperature climbing at {temp_slope_per_min:+.1f} °C/min — monitor cooling."
        elif iso_anomaly:
            forecast_status = "Anomaly Detected (Novel Pattern)"
            forecast_detail = "Sensor combination deviates from healthy operating baseline."
        elif r.get("motor_speed", 0) >= 120 and actual_curr < 0.02:
            forecast_status = "Warning: No Load / Open Motor Circuit"
            forecast_detail = f"PWM is {r.get('motor_speed')} but current is {actual_curr:.3f} A (check motor/battery)."
        else:
            forecast_status = "Healthy — Stable Operation"
            forecast_detail = f"Current ({actual_curr:.3f} A) matches expected baseline ({expected_curr:.3f} A); thermal trend {temp_slope_per_min:+.1f} °C/min."

    return {
        "health_score": health_score,
        "failure_risk": failure_risk,
        "expected_current": expected_curr,
        "current_deviation": curr_diff,
        "temp_slope_per_min": temp_slope_per_min,
        "vibration_rate": vib_rate,
        "iso_anomaly": iso_anomaly,
        "iso_score": iso_score,
        "probabilities": probs,
        "forecast_status": forecast_status,
        "forecast_detail": forecast_detail,
    }


def classify(r):
    global model, model_type
    x = pd.DataFrame([[r[k] for k in FEATURES]], columns=FEATURES)
    if model is not None and model_type == "supervised":
        try:
            pred = str(model.predict(x)[0])
            score = None
            if hasattr(model, "predict_proba"):
                try:
                    probs = model.predict_proba(x)[0]
                    score = float(np.max(probs))
                except Exception:
                    pass
            return pred, "supervised", score
        except Exception as e:
            return f"MODEL_ERR: {e}", "supervised_error", None

    if model is not None and model_type == "isolation_forest":
        try:
            p = int(model.predict(x)[0])
            score = float(model.decision_function(x)[0])
            return ("ANOMALY" if p == -1 else "NORMAL"), "anomaly_detection", score
        except Exception:
            pass

    warnings = []
    if r["temperature"] >= 50:
        warnings.append("HIGH_TEMPERATURE")
    if abs(r["current"]) >= 0.45:
        warnings.append("HIGH_CURRENT")
    if r["acceleration"] >= 15:
        warnings.append("HIGH_VIBRATION")
    if r["vibration"]:
        warnings.append("VIBRATION_TRIGGER")
    return ("WARNING: " + ", ".join(warnings) if warnings else "NORMAL (provisional)"), "starter_rules", None


def load_model():
    global model, anomaly_model, current_baseline, model_classes, model_metrics, dataset_source, model_type, model_message
    if MODEL.exists():
        try:
            b = joblib.load(MODEL)
            model = b["model"]
            anomaly_model = b.get("anomaly_model")
            current_baseline = b.get("current_baseline")
            model_classes = b.get("classes", [])
            model_metrics = b.get("metrics", {})
            dataset_source = b.get("dataset_source", "Custom training CSV")
            model_type = b["model_type"]
            model_message = b.get("message", "Trained model loaded successfully.")
            print(f"[ML Model] Loaded {model_type} from {MODEL.name}")
        except Exception as e:
            model = None
            anomaly_model = None
            current_baseline = None
            model_type = "rules"
            model_message = f"Model load error: {e}"
            print(f"[ML Model Error] {e}")


def save(d):
    global latest, last_seen, last_seen_epoch, latest_predictive
    r = {k: num(d, k) for k in FEATURES}
    r["vibration"] = int(bool(round(r["vibration"])))
    r["motor_running"] = int(bool(round(r["motor_running"])))
    r["motor_speed"] = int(np.clip(r["motor_speed"], 0, 255))
    r["device_time_ms"] = int(num(d, "time_ms", d.get("device_time_ms", 0)))
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pred, ptype, score = classify(r)
    rec = {"timestamp": stamp, **r, "prediction": pred, "prediction_type": ptype, "anomaly_score": score}
    with lock:
        pred_meta = compute_predictive_metrics(rec, list(history)[-30:])
        with closing(db()) as c, c:
            c.execute(
                "INSERT INTO readings(timestamp,payload,prediction,prediction_type,anomaly_score) VALUES(?,?,?,?,?)",
                (stamp, json.dumps(r), pred, ptype, score)
            )
        with CSV.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(rec)
        latest = rec
        latest_predictive = pred_meta
        history.append(rec)
        last_seen = stamp
        last_seen_epoch = time.time()
    return rec, pred_meta


# ========== USB SERIAL BACKGROUND WORKER ==========
def serial_worker(port, baud):
    global serial_running, serial_status, serial_conn
    print(f"[Serial Bridge] Opening {port} at {baud} baud...")
    try:
        conn = serial.Serial(port, baud, timeout=1)
        conn.reset_input_buffer()
        serial_conn = conn
        serial_status = f"Connected to {port}"
        print(f"[Serial Bridge] Connected to {port}")
    except serial.SerialException as e:
        err = str(e)
        if "PermissionError" in err or "Access is denied" in err:
            serial_status = f"Access denied on {port} (port busy — close Arduino Serial Monitor!)"
        elif "FileNotFoundError" in err:
            serial_status = f"Port {port} not found (unplug & reconnect ESP32 USB cable)"
        else:
            serial_status = f"Error opening {port}: {e}"
        print(f"[Serial Bridge Error] {serial_status}")
        serial_running = False
        return

    csv_keys = ["time_ms", "temperature", "humidity", "ax", "ay", "az", "gx", "gy", "gz", "acceleration", "gyroscope", "vibration", "current", "motor_running", "motor_speed"]
    disconnect_reason = "Disconnected"

    while serial_running and conn.is_open:
        try:
            line = conn.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == len(csv_keys):
                try:
                    vals = [float(p) for p in parts]
                    d = dict(zip(csv_keys, vals))
                    save(d)
                except ValueError:
                    pass
            elif "STATUS:" in line:
                print(f"[ESP32] {line}")
        except Exception as e:
            if serial_running:
                disconnect_reason = f"Serial connection lost ({e})"
                print(f"[Serial Read Error] {e}")
            break

    try:
        conn.close()
    except Exception:
        pass
    serial_conn = None
    serial_running = False
    serial_status = disconnect_reason
    print(f"[Serial Bridge] Closed {port}")


# ========== WEB ROUTES ==========
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/sensor", methods=["POST"])
def sensor():
    if not request.is_json:
        return jsonify(ok=False, error="Send JSON with Content-Type application/json"), 415
    d = request.get_json(silent=True)
    if not isinstance(d, dict):
        return jsonify(ok=False, error="Invalid JSON object"), 400
    required = ["temperature", "humidity", "ax", "ay", "az", "vibration", "current"]
    missing = [k for k in required if k not in d]
    if missing:
        return jsonify(ok=False, error="Missing fields: " + ", ".join(missing)), 400
    r, pred_meta = save(d)
    cmd = pending_wifi_commands.popleft() if pending_wifi_commands else None
    resp = {
        "ok": True,
        "prediction": r["prediction"],
        "prediction_type": r["prediction_type"],
        "anomaly_score": r.get("anomaly_score"),
        "health_score": pred_meta.get("health_score"),
        "failure_risk": pred_meta.get("failure_risk"),
    }
    if cmd:
        resp["command"] = cmd
    return jsonify(resp)


@app.route("/api/latest")
def api_latest():
    with lock:
        is_live = bool(last_seen_epoch and (time.time() - last_seen_epoch) < 10.0)
        return jsonify(
            connected=is_live,
            has_data=bool(last_seen),
            last_seen=last_seen,
            latest=latest,
            predictive=latest_predictive,
            history=list(history)[-100:],
            model_type=model_type,
            model_message=model_message,
            model_metrics=model_metrics,
            dataset_source=dataset_source,
            local_ip=get_local_ip(),
            serial_status=serial_status,
            serial_running=serial_running
        )


@app.route("/api/history")
def api_history():
    try:
        raw_limit = int(request.args.get("limit", 200))
    except (TypeError, ValueError):
        raw_limit = 200
    limit = min(max(raw_limit, 1), 2000)
    with closing(db()) as c:
        rows = c.execute("SELECT timestamp,payload,prediction,prediction_type,anomaly_score FROM readings ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for q in reversed(rows):
        r = json.loads(q["payload"])
        r.update(timestamp=q["timestamp"], prediction=q["prediction"], prediction_type=q["prediction_type"], anomaly_score=q["anomaly_score"])
        out.append(r)
    return jsonify(out)


@app.route("/download/csv")
def download():
    if not CSV.exists():
        return jsonify(error="No data yet"), 404
    return send_file(CSV, as_attachment=True, download_name="motor_sensor_data.csv")


@app.route("/api/model/reload", methods=["POST"])
def reload():
    load_model()
    return jsonify(model_type=model_type, message=model_message, metrics=model_metrics, dataset_source=dataset_source)


@app.route("/health")
def health():
    return jsonify(status="running", last_seen=last_seen, model_type=model_type, local_ip=get_local_ip(), dataset_source=dataset_source)


# ========== SERIAL & HARDWARE CONTROLS ==========
@app.route("/api/serial/ports")
def list_serial_ports():
    ports = []
    if HAS_SERIAL:
        for p in serial.tools.list_ports.comports():
            ports.append({"device": p.device, "description": p.description, "hwid": p.hwid})
    return jsonify(ports=ports, serial_running=serial_running, serial_status=serial_status)


@app.route("/api/serial/toggle", methods=["POST"])
def toggle_serial():
    global serial_thread, serial_running, serial_status
    if not HAS_SERIAL:
        return jsonify(ok=False, error="pyserial is not installed"), 500

    data = request.get_json(silent=True) or {}
    action = data.get("action", "toggle")
    port = data.get("port", "COM5")

    if action == "connect" or (action == "toggle" and not serial_running):
        if serial_running:
            return jsonify(ok=True, message="Already running", status=serial_status, running=True)
        serial_status = f"Connecting to {port}..."
        serial_running = True
        serial_thread = threading.Thread(target=serial_worker, args=(port, serial_baud), daemon=True)
        serial_thread.start()
        time.sleep(0.6)
        if not serial_running:
            return jsonify(ok=False, error=serial_status, status=serial_status, running=False), 400
        return jsonify(ok=True, message=f"Connected to {port}", status=serial_status, running=serial_running)
    else:
        serial_running = False
        time.sleep(0.3)
        return jsonify(ok=True, message="Disconnected", status=serial_status, running=serial_running)


@app.route("/api/serial/command", methods=["POST"])
def send_serial_cmd():
    global serial_conn
    data = request.get_json(silent=True) or {}
    cmd = str(data.get("cmd", "")).strip()
    if cmd not in ("r", "R", "s", "S", "+", "-"):
        return jsonify(ok=False, error="Invalid or missing command"), 400
    if serial_conn and serial_conn.is_open:
        try:
            serial_conn.write(cmd.encode("utf-8"))
            return jsonify(ok=True, mode="serial", message=f"Sent '{cmd}' via USB Serial")
        except Exception as e:
            return jsonify(ok=False, error=str(e)), 500
    if last_seen_epoch and (time.time() - last_seen_epoch) < 10.0:
        pending_wifi_commands.append(cmd.lower())
        return jsonify(ok=True, mode="wifi", message=f"Queued '{cmd}' for next Wi-Fi packet")
    return jsonify(ok=False, error="ESP32 not connected (connect USB Serial or start Wi-Fi stream first)"), 400


@app.route("/api/simulate", methods=["POST"])
def simulate_sample():
    """Generates a test sample to verify end-to-end dashboard and ML without ESP32."""
    data = request.get_json(silent=True) or {}
    condition = data.get("condition", "NORMAL")
    now_ms = int(time.time() * 1000)
    if condition == "OVERLOAD":
        sample = {"time_ms": now_ms, "temperature": 44.0, "humidity": 52.0, "ax": 0.4, "ay": 0.3, "az": 9.9, "gx": 0.04, "gy": 0.03, "gz": 0.05, "acceleration": 9.95, "gyroscope": 0.07, "vibration": 0, "current": 0.68, "motor_running": 1, "motor_speed": 180}
    elif condition == "BEARING_FAULT":
        sample = {"time_ms": now_ms, "temperature": 34.0, "humidity": 54.0, "ax": 7.5, "ay": 9.2, "az": 14.8, "gx": 0.45, "gy": 0.62, "gz": 0.38, "acceleration": 18.9, "gyroscope": 0.85, "vibration": 1, "current": 0.16, "motor_running": 1, "motor_speed": 200}
    elif condition == "OVERHEATING":
        sample = {"time_ms": now_ms, "temperature": 62.5, "humidity": 44.0, "ax": 0.2, "ay": 0.2, "az": 9.85, "gx": 0.02, "gy": 0.02, "gz": 0.03, "acceleration": 9.86, "gyroscope": 0.04, "vibration": 0, "current": 0.15, "motor_running": 1, "motor_speed": 175}
    elif condition == "EARLY_WARNING":
        sample = {"time_ms": now_ms, "temperature": 39.0, "humidity": 50.0, "ax": 0.2, "ay": 0.2, "az": 9.85, "gx": 0.04, "gy": 0.04, "gz": 0.03, "acceleration": 9.86, "gyroscope": 0.06, "vibration": 0, "current": 0.165, "motor_running": 1, "motor_speed": 200}
    elif condition == "MOTOR_OFF":
        sample = {"time_ms": now_ms, "temperature": 26.2, "humidity": 51.0, "ax": 0.0, "ay": 0.0, "az": 9.8, "gx": 0.0, "gy": 0.0, "gz": 0.0, "acceleration": 9.8, "gyroscope": 0.0, "vibration": 0, "current": 0.01, "motor_running": 0, "motor_speed": 0}
    else:
        sample = {"time_ms": now_ms, "temperature": 26.5, "humidity": 51.0, "ax": 0.0, "ay": 0.0, "az": 9.8, "gx": 0.0, "gy": 0.0, "gz": 0.0, "acceleration": 9.8, "gyroscope": 0.0, "vibration": 0, "current": 0.095, "motor_running": 1, "motor_speed": 200}
    rec, pred_meta = save(sample)
    return jsonify(ok=True, saved=rec, predictive=pred_meta)


init()
load_model()

if __name__ == "__main__":
    local_ip = get_local_ip()
    print("=" * 65)
    print("  IoT MOTOR FAILURE PREDICTION DASHBOARD")
    print("=" * 65)
    print(f"  * Web Dashboard:          http://127.0.0.1:5000")
    print(f"  * ESP32 Wi-Fi Target URL: http://{local_ip}:5000/sensor")
    print(f"  * Local IP Address:       {local_ip}")
    print(f"  * Dataset:                {dataset_source}")
    print("=" * 65)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
