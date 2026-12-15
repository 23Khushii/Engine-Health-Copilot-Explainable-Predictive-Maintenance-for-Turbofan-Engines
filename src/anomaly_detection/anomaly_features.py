"""Causal features for early-life reference anomaly detection."""
import numpy as np
from src.models.xgboost_inference import validate_inference_input

SENSORS = [f"sensor_{i}" for i in range(1,22)]
MODES = ("A0", "A1", "A2", "A3")

def select_sensors(history):
    sensors = [s for s in SENSORS if history[s].nunique() > 1]
    if not sensors:
        raise ValueError("No varying sensors")
    return sensors

def features(history, sensors, mode):
    if mode not in MODES or not sensors or len(set(sensors)) != len(sensors) or not set(sensors) <= set(SENSORS):
        raise ValueError("Invalid feature configuration")
    h = validate_inference_input(history)
    x = h[sensors].copy()
    groups = h.groupby("engine_id", sort=False)
    for s in sensors:
        if mode in ("A1", "A3"):
            x[s+"_mean"] = groups[s].transform(lambda v: v.rolling(10,min_periods=1).mean())
            x[s+"_std"] = groups[s].transform(lambda v: v.rolling(10,min_periods=1).std(ddof=0))
        if mode in ("A2", "A3"):
            x[s+"_deviation"] = h[s] - groups[s].transform("first")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Nonfinite features")
    return h[["engine_id","cycle"]], x
