"""
generate_dataset.py
Adapts the real UCI AI4I 2020 Predictive Maintenance Dataset (data/ai4i2020.csv, 10,000 samples)
together with real hardware baseline calibration (3V DC motor + ESP32 sensors)
into the 14-feature motor telemetry schema at data/labeled_data.csv.

Classes:
  - NORMAL         : Healthy operating envelope across PWM speeds (50-255)
  - EARLY_WARNING  : Pre-failure degradation (high tool wear / creeping current / mild thermal or vibration drift)
  - OVERLOAD       : Excessive current / torque draw for the given speed (OSF / PWF failure modes)
  - BEARING_FAULT  : Mechanical vibration / imbalance / bearing wear (TWF failure mode)
  - OVERHEATING    : Thermal dissipation failure / excessive motor temperature (HDF failure mode)
  - MOTOR_OFF      : Motor stopped (PWM = 0, current ~ 0 A)
"""

import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

AI4I_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
AI4I_PATH = Path("data/ai4i2020.csv")
OUT_PATH = Path("data/labeled_data.csv")

np.random.seed(42)


def ensure_ai4i_dataset() -> pd.DataFrame:
    AI4I_PATH.parent.mkdir(exist_ok=True)
    if not AI4I_PATH.exists():
        print(f"Downloading UCI AI4I 2020 Predictive Maintenance Dataset from {AI4I_URL} ...")
        urllib.request.urlretrieve(AI4I_URL, AI4I_PATH)
    df = pd.read_csv(AI4I_PATH)
    print(f"Loaded UCI AI4I 2020 dataset: {len(df)} rows, {df['Machine failure'].sum()} total failures.")
    return df


def expected_motor_current(pwm: float) -> float:
    """Empirical speed-to-current curve observed on the 3V DC motor (0.045 A @ PWM 55 -> 0.115 A @ PWM 255)."""
    if pwm <= 0:
        return 0.01
    return 0.028 + 0.00034 * pwm


def build_imu(accel_mag: float, gyro_mag: float) -> tuple:
    if accel_mag > 11.5:
        ax = np.random.normal(0, accel_mag * 0.40)
        ay = np.random.normal(0, accel_mag * 0.40)
        az = np.random.normal(9.8, accel_mag * 0.25)
    else:
        ax = np.random.normal(0, 0.22)
        ay = np.random.normal(0, 0.22)
        az = np.random.normal(9.8, 0.15)
    accel_actual = float(np.sqrt(ax**2 + ay**2 + az**2))

    gx = np.random.normal(0, max(gyro_mag * 0.5, 0.001))
    gy = np.random.normal(0, max(gyro_mag * 0.5, 0.001))
    gz = np.random.normal(0, max(gyro_mag * 0.5, 0.001))
    gyro_actual = float(np.sqrt(gx**2 + gy**2 + gz**2))
    if gyro_mag == 0:
        gx = gy = gz = gyro_actual = 0.0
    return round(ax, 3), round(ay, 3), round(az, 3), round(gx, 3), round(gy, 3), round(gz, 3), round(accel_actual, 3), round(gyro_actual, 3)


def map_ai4i_row(row: pd.Series) -> dict:
    air_c = row["Air temperature [K]"] - 273.15
    proc_c = row["Process temperature [K]"] - 273.15
    rpm = float(row["Rotational speed [rpm]"])
    torque = float(row["Torque [Nm]"])
    wear = float(row["Tool wear [min]"])
    failure = int(row["Machine failure"])
    hdf = int(row["HDF"])
    pwf = int(row["PWF"])
    osf = int(row["OSF"])
    twf = int(row["TWF"])

    # Map AI4I RPM (1168 - 2886) -> ESP32 PWM (55 - 255)
    pwm = int(np.clip(55 + (rpm - 1168.0) / (2886.0 - 1168.0) * 200.0, 55, 255))
    base_curr = expected_motor_current(pwm)
    # Normalized torque ratio centered around AI4I normal mean (39.6 Nm)
    torque_ratio = torque / 39.6

    # Map label & physical sensor signature
    if failure == 0:
        if wear >= 175 or torque >= 54.0 or (proc_c - air_c) <= 8.9:
            label = "EARLY_WARNING"
            temp = np.clip(air_c + np.random.uniform(7.0, 14.0), 33.0, 46.0)
            curr = base_curr * np.clip(torque_ratio * np.random.uniform(1.15, 1.55), 1.35, 2.2)
            accel_target = np.random.uniform(11.0, 13.8) if wear >= 175 else np.random.uniform(9.8, 11.4)
            gyro_target = np.random.uniform(0.08, 0.25) if wear >= 175 else np.random.uniform(0.0, 0.12)
            vib = 1 if (wear >= 195 and np.random.random() < 0.25) else 0
        else:
            label = "NORMAL"
            temp = np.clip(air_c + np.random.uniform(-2.0, 4.5), 22.0, 34.5)
            curr = base_curr * np.clip(0.85 + 0.25 * (torque_ratio - 1.0), 0.70, 1.25)
            # Include baseline readings with MPU6050 flat or active
            if np.random.random() < 0.35:
                accel_target, gyro_target = 9.8, 0.0
            else:
                accel_target = np.random.uniform(9.65, 10.35)
                gyro_target = np.random.uniform(0.0, 0.06)
            vib = 0
    else:
        if hdf == 1:
            label = "OVERHEATING"
            temp = np.clip(proc_c + np.random.uniform(14.0, 34.0), 48.0, 82.0)
            curr = base_curr * np.random.uniform(1.2, 1.9)
            accel_target = np.random.uniform(9.8, 12.0)
            gyro_target = np.random.uniform(0.0, 0.15)
            vib = 1 if np.random.random() < 0.2 else 0
        elif twf == 1:
            label = "BEARING_FAULT"
            temp = np.clip(air_c + np.random.uniform(5.0, 16.0), 30.0, 48.0)
            curr = base_curr * np.random.uniform(1.3, 2.1)
            accel_target = np.random.uniform(14.5, 25.0)
            gyro_target = np.random.uniform(0.28, 0.95)
            vib = 1 if np.random.random() < 0.85 else 0
        elif osf == 1 or pwf == 1:
            label = "OVERLOAD"
            temp = np.clip(air_c + np.random.uniform(8.0, 22.0), 35.0, 62.0)
            curr = max(base_curr * np.random.uniform(2.6, 5.5), np.random.uniform(0.28, 1.45))
            accel_target = np.random.uniform(10.0, 13.5)
            gyro_target = np.random.uniform(0.02, 0.20)
            vib = 1 if np.random.random() < 0.35 else 0
        else:
            label = "EARLY_WARNING"
            temp = np.clip(air_c + np.random.uniform(6.0, 13.0), 32.0, 45.0)
            curr = base_curr * np.random.uniform(1.4, 2.0)
            accel_target = np.random.uniform(11.2, 13.5)
            gyro_target = np.random.uniform(0.08, 0.22)
            vib = 1 if np.random.random() < 0.2 else 0

    hum = np.random.uniform(40.0, 68.0)
    if accel_target == 9.8 and gyro_target == 0.0:
        ax, ay, az, gx, gy, gz, accel_actual, gyro_actual = 0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 9.8, 0.0
    else:
        ax, ay, az, gx, gy, gz, accel_actual, gyro_actual = build_imu(accel_target, gyro_target)

    return {
        "temperature": round(float(temp), 2),
        "humidity": round(float(hum), 2),
        "ax": ax,
        "ay": ay,
        "az": az,
        "gx": gx,
        "gy": gy,
        "gz": gz,
        "acceleration": accel_actual,
        "gyroscope": gyro_actual,
        "vibration": int(vib),
        "current": round(float(curr), 3),
        "motor_running": 1,
        "motor_speed": pwm,
        "label": label,
    }


def make_extra_fault_and_off_samples() -> list:
    """Boost minority failure classes using AI4I distributions + real MOTOR_OFF baseline."""
    rows = []
    # MOTOR_OFF (600 samples matching real idle ESP32 readings)
    for _ in range(600):
        ax, ay, az, gx, gy, gz, acc, gyr = (0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 9.8, 0.0) if np.random.random() < 0.6 else build_imu(9.8, 0.0)
        rows.append({
            "temperature": round(np.random.uniform(22.0, 32.0), 2),
            "humidity": round(np.random.uniform(42.0, 68.0), 2),
            "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
            "acceleration": acc, "gyroscope": gyr,
            "vibration": 0,
            "current": round(np.random.uniform(0.0, 0.045), 3),
            "motor_running": 0,
            "motor_speed": 0,
            "label": "MOTOR_OFF",
        })

    # Real hardware NORMAL sweep across PWM 55..255 (600 samples)
    for _ in range(600):
        pwm = int(np.random.uniform(55, 256))
        base = expected_motor_current(pwm)
        curr = max(0.035, base + np.random.normal(0, 0.012))
        if np.random.random() < 0.5:
            ax, ay, az, gx, gy, gz, acc, gyr = 0.0, 0.0, 9.8, 0.0, 0.0, 0.0, 9.8, 0.0
        else:
            ax, ay, az, gx, gy, gz, acc, gyr = build_imu(np.random.uniform(9.7, 10.2), np.random.uniform(0.0, 0.05))
        rows.append({
            "temperature": round(np.random.uniform(23.5, 33.5), 2),
            "humidity": round(np.random.uniform(45.0, 65.0), 2),
            "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
            "acceleration": acc, "gyroscope": gyr,
            "vibration": 0,
            "current": round(float(curr), 3),
            "motor_running": 1,
            "motor_speed": pwm,
            "label": "NORMAL",
        })

    # Rebalance OVERLOAD, BEARING_FAULT, OVERHEATING (~500 each)
    for _ in range(450):
        pwm = int(np.random.uniform(60, 256))
        curr = max(expected_motor_current(pwm) * np.random.uniform(2.8, 6.0), np.random.uniform(0.26, 1.80))
        ax, ay, az, gx, gy, gz, acc, gyr = build_imu(np.random.uniform(9.8, 13.0), np.random.uniform(0.0, 0.18))
        rows.append({
            "temperature": round(np.random.uniform(30.0, 52.0), 2),
            "humidity": round(np.random.uniform(40.0, 65.0), 2),
            "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
            "acceleration": acc, "gyroscope": gyr,
            "vibration": 1 if np.random.random() < 0.25 else 0,
            "current": round(float(curr), 3),
            "motor_running": 1,
            "motor_speed": pwm,
            "label": "OVERLOAD",
        })

    for _ in range(450):
        pwm = int(np.random.uniform(60, 256))
        curr = expected_motor_current(pwm) * np.random.uniform(1.2, 2.2)
        ax, ay, az, gx, gy, gz, acc, gyr = build_imu(np.random.uniform(14.0, 26.0), np.random.uniform(0.25, 0.95))
        rows.append({
            "temperature": round(np.random.uniform(26.0, 44.0), 2),
            "humidity": round(np.random.uniform(42.0, 65.0), 2),
            "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
            "acceleration": acc, "gyroscope": gyr,
            "vibration": 1 if np.random.random() < 0.85 else 0,
            "current": round(float(curr), 3),
            "motor_running": 1,
            "motor_speed": pwm,
            "label": "BEARING_FAULT",
        })

    for _ in range(450):
        pwm = int(np.random.uniform(60, 256))
        curr = expected_motor_current(pwm) * np.random.uniform(1.1, 1.9)
        ax, ay, az, gx, gy, gz, acc, gyr = build_imu(np.random.uniform(9.8, 12.0), np.random.uniform(0.0, 0.12))
        rows.append({
            "temperature": round(np.random.uniform(47.0, 82.0), 2),
            "humidity": round(np.random.uniform(35.0, 60.0), 2),
            "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz,
            "acceleration": acc, "gyroscope": gyr,
            "vibration": 1 if np.random.random() < 0.15 else 0,
            "current": round(float(curr), 3),
            "motor_running": 1,
            "motor_speed": pwm,
            "label": "OVERHEATING",
        })

    return rows


def main():
    ai4i = ensure_ai4i_dataset()
    mapped = [map_ai4i_row(row) for _, row in ai4i.iterrows()]
    extra = make_extra_fault_and_off_samples()
    df = pd.DataFrame(mapped + extra).sample(frac=1.0, random_state=42).reset_index(drop=True)
    OUT_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(df)} adapted samples to {OUT_PATH}")
    print("\nClass distribution:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
