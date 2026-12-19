import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "temperature", "humidity", "ax", "ay", "az",
    "gx", "gy", "gz", "acceleration", "gyroscope",
    "vibration", "current", "motor_running", "motor_speed",
]


def fit_current_baseline(X: pd.DataFrame, y: pd.Series) -> Pipeline | None:
    """Fit expected motor current vs PWM speed on healthy running motor samples."""
    mask = (y == "NORMAL") & (X["motor_running"] == 1) & (X["motor_speed"] > 0)
    if mask.sum() < 15:
        return None
    sub = X.loc[mask]
    reg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", Ridge(alpha=1.0)),
    ])
    reg.fit(sub[["motor_speed"]], sub["current"])
    return reg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["supervised", "anomaly"], default="supervised")
    p.add_argument("--csv", default="data/labeled_data.csv")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise SystemExit("Missing columns: " + ", ".join(missing))

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
    valid = X.notna().any(axis=1)
    X = X.loc[valid]
    if len(X) < 30:
        raise SystemExit("Collect at least 30 valid readings; hundreds or more per condition are preferable.")

    if a.mode == "supervised":
        if "label" not in df:
            raise SystemExit("Supervised mode requires a 'label' column.")
        y = df.loc[X.index, "label"].astype(str)
        if y.nunique() < 2 or y.value_counts().min() < 2:
            raise SystemExit("Need at least two classes and at least two rows per class.")

        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                min_samples_leaf=2,
                n_jobs=-1,
            )),
        ])
        pipe.fit(Xtr, ytr)
        yp = pipe.predict(Xte)
        acc = float(accuracy_score(yte, yp))
        mf1 = float(f1_score(yte, yp, average="macro", zero_division=0))

        print(classification_report(yte, yp, zero_division=0))
        print("Confusion matrix:\n", confusion_matrix(yte, yp))
        print(f"Held-out Accuracy: {acc:.4f} | Macro F1: {mf1:.4f}")

        # Fit unsupervised Isolation Forest on NORMAL samples only for novelty/anomaly scoring
        normal_mask = (y == "NORMAL")
        X_norm = X.loc[normal_mask] if normal_mask.sum() >= 30 else X
        iso_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", IsolationForest(n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1)),
        ])
        iso_pipe.fit(X_norm)

        # Fit speed-to-current predictive baseline
        curr_reg = fit_current_baseline(X, y)

        bundle = {
            "model": pipe,
            "anomaly_model": iso_pipe,
            "current_baseline": curr_reg,
            "model_type": "supervised",
            "classes": [str(c) for c in pipe.named_steps["model"].classes_],
            "metrics": {"accuracy": round(acc, 4), "macro_f1": round(mf1, 4), "train_rows": int(len(X))},
            "dataset_source": "UCI AI4I 2020 Predictive Maintenance (10,000 rows) + ESP32 3V Motor Calibration",
            "message": f"Predictive Ensemble (Random Forest + Isolation Forest + Speed-Current Baseline) · Acc {acc*100:.1f}%",
        }
    else:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", IsolationForest(n_estimators=250, contamination=0.05, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(X)
        print("Rows:", len(X), "flagged in training:", int((pipe.predict(X) == -1).sum()))
        bundle = {
            "model": pipe,
            "anomaly_model": pipe,
            "current_baseline": None,
            "model_type": "isolation_forest",
            "classes": ["NORMAL", "ANOMALY"],
            "metrics": {"train_rows": int(len(X))},
            "dataset_source": str(a.csv),
            "message": "Isolation Forest trained; validate anomaly scores against known conditions.",
        }

    Path("models").mkdir(exist_ok=True)
    joblib.dump(bundle, "models/failure_model.joblib")
    print("Saved models/failure_model.joblib. Restart server or POST /api/model/reload.")


if __name__ == "__main__":
    main()
