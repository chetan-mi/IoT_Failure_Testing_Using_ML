import tempfile
from pathlib import Path
import app as app_module


def test():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        app_module.DB = tmp / "test_readings.db"
        app_module.CSV = tmp / "test_sensor_data.csv"
        app_module.latest = {}
        app_module.latest_predictive = {}
        app_module.history.clear()
        app_module.last_seen = None
        app_module.last_seen_epoch = 0.0
        app_module.init()

        client = app_module.app.test_client()

        print("1. Testing GET /health...")
        res = client.get("/health")
        assert res.status_code == 200
        data = res.get_json()
        print("   Health:", data)
        assert data["status"] == "running"
        assert data["model_type"] == "supervised"
        assert "AI4I 2020" in data.get("dataset_source", "")

        print("2. Testing POST /sensor (Real 3V motor NORMAL condition)...")
        normal_payload = {
            "time_ms": 12000,
            "temperature": 26.5,
            "humidity": 51.0,
            "ax": 0.0, "ay": 0.0, "az": 9.8,
            "gx": 0.0, "gy": 0.0, "gz": 0.0,
            "acceleration": 9.8,
            "gyroscope": 0.0,
            "vibration": 0,
            "current": 0.095,
            "motor_running": 1,
            "motor_speed": 200,
        }
        res = client.post("/sensor", json=normal_payload)
        assert res.status_code == 200
        data = res.get_json()
        print("   NORMAL output:", data)
        assert data["ok"] is True
        assert data["prediction"] == "NORMAL"
        assert data["health_score"] >= 85.0

        print("3. Testing POST /api/simulate (EARLY_WARNING, BEARING_FAULT, OVERLOAD, OVERHEATING, MOTOR_OFF)...")
        for cond in ["EARLY_WARNING", "BEARING_FAULT", "OVERLOAD", "OVERHEATING", "MOTOR_OFF"]:
            res = client.post("/api/simulate", json={"condition": cond})
            assert res.status_code == 200
            d = res.get_json()
            pred = d["saved"]["prediction"]
            hs = d["predictive"]["health_score"]
            print(f"   {cond} -> predicted={pred}, health_score={hs}%, forecast={d['predictive']['forecast_status']}")
            assert pred == cond, f"Expected {cond}, got {pred}"

        print("4. Testing GET /api/latest predictive payload...")
        res = client.get("/api/latest")
        assert res.status_code == 200
        latest = res.get_json()
        assert "predictive" in latest
        assert "probabilities" in latest["predictive"]
        assert "expected_current" in latest["predictive"]
        assert "forecast_status" in latest["predictive"]

        print("5. Testing Wi-Fi command queue & validation...")
        res = client.post("/sensor", json={"temperature": 30})
        assert res.status_code == 400
        res = client.post("/api/serial/command", json={"cmd": "r"})
        assert res.status_code == 200
        assert res.get_json()["mode"] == "wifi"
        res = client.post("/sensor", json=normal_payload)
        assert res.status_code == 200
        assert res.get_json().get("command") == "r"
        res = client.post("/api/serial/toggle", json={"action": "connect", "port": "COM99"})
        assert res.status_code == 400
        assert res.get_json()["ok"] is False

        print("\n=======================================================")
        print(" ALL PREDICTIVE ML & DASHBOARD TESTS PASSED!")
        print("=======================================================")


if __name__ == "__main__":
    test()
