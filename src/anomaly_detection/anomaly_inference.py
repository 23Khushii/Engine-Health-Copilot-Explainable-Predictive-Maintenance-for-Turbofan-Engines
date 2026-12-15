"""Offline anomaly inference using trusted, locally generated artifacts."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import sklearn
from .isolation_forest import AnomalyModel

DEFAULT_DIR = Path(__file__).resolve().parents[2] / 'models/FD001/final_anomaly'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def persistent_alerts(scores, persistence=5):
    if type(persistence) is not int or persistence < 1:
        raise ValueError('Invalid persistence')
    out = scores.sort_values(['engine_id','cycle']).copy()
    if out.duplicated(['engine_id','cycle']).any() or not out.groupby('engine_id').cycle.diff().dropna().eq(1).all():
        raise ValueError('Expected unique contiguous cycles')
    out['Persistent_Alert'] = out.groupby('engine_id')['Is_Anomalous'].transform(lambda s: s.astype(int).rolling(persistence,min_periods=persistence).sum().eq(persistence))
    return out

class AnomalyInferenceEngine:
    def __init__(self, model_dir=DEFAULT_DIR):
        folder = Path(model_dir)
        self.metadata = json.loads((folder/'model_metadata.json').read_text(encoding='utf-8'))
        if self.metadata['sklearn_version'] != sklearn.__version__:
            raise ValueError('scikit-learn version mismatch; retrain artifact')
        path = folder/'anomaly_model.joblib'
        if digest(path) != self.metadata['sha256']:
            raise ValueError('Artifact checksum mismatch')
        self.model = joblib.load(path)  # Trusted local artifacts only.
        if not isinstance(self.model, AnomalyModel) or not hasattr(self.model,'reference_scores'):
            raise ValueError('Invalid anomaly artifact')
        if self.model.threshold(self.metadata['percentile']) != self.metadata['threshold']:
            raise ValueError('Threshold mismatch')
    def predict(self, history):
        out = self.model.predict(history, percentile=self.metadata['percentile'])
        if not np.isfinite(out.Anomaly_Score).all():
            raise ValueError('Nonfinite scores')
        return persistent_alerts(out,self.metadata['persistence'])
    def predict_latest(self, history):
        return self.predict(history).groupby('engine_id',sort=False).tail(1).reset_index(drop=True)
