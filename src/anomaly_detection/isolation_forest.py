"""Higher scores indicate greater departure from the reference distribution."""
import numpy as np
from sklearn.ensemble import IsolationForest
from .anomaly_features import features, select_sensors
from src.models.xgboost_inference import validate_inference_input

class AnomalyModel:
    def __init__(self, mode="A0", reference_cycles=30, n_estimators=200, seed=42):
        if reference_cycles < 1 or n_estimators < 1:
            raise ValueError("Invalid model configuration")
        self.mode, self.reference_cycles = mode, reference_cycles
        self.n_estimators, self.seed = n_estimators, seed

    def fit(self, history):
        h = validate_inference_input(history)
        reference = h.loc[h.cycle <= self.reference_cycles]
        self.sensors = select_sensors(reference)
        _, x = features(reference, self.sensors, self.mode)
        self.model = IsolationForest(n_estimators=self.n_estimators, random_state=self.seed, n_jobs=4, contamination="auto").fit(x)
        self.reference_scores = -self.model.score_samples(x)
        return self

    def threshold(self, percentile):
        if not 0 < percentile < 100:
            raise ValueError("Invalid percentile")
        return float(np.percentile(self.reference_scores, percentile))

    def score(self, history):
        keys, x = features(history, self.sensors, self.mode)
        keys = keys.copy()
        keys["Anomaly_Score"] = -self.model.score_samples(x)
        return keys

    def predict(self, history, percentile=97.5):
        out = self.score(history)
        out["Anomaly_Threshold"] = self.threshold(percentile)
        out["Is_Anomalous"] = out.Anomaly_Score > out.Anomaly_Threshold
        return out
