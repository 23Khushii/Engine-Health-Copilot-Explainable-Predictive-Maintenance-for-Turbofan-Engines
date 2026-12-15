"""Health inference with explicit configuration selection."""
from .scoring import score,KEYS
class HealthInferenceEngine:
    def __init__(self, configuration="H6", uncertainty=None, anomaly=None):
        from .scoring import WEIGHTS
        if configuration not in WEIGHTS: raise ValueError('Unknown configuration')
        self.configuration=configuration
        if uncertainty is None:
            from src.uncertainty.inference import UncertaintyInferenceEngine
            uncertainty=UncertaintyInferenceEngine()
        if anomaly is None:
            from src.anomaly_detection.anomaly_inference import AnomalyInferenceEngine
            anomaly=AnomalyInferenceEngine()
        self.uncertainty=uncertainty; self.anomaly=anomaly
    def _predict(self,history,method):
        u=getattr(self.uncertainty,method)(history,coverage=.9); a=getattr(self.anomaly,method)(history)
        d=u.merge(a,on=KEYS,validate='one_to_one')
        if len(d)!=len(u) or len(d)!=len(a): raise ValueError('Inference key mismatch')
        return score(d,self.configuration)
    def predict_latest(self,history): return self._predict(history,'predict_latest')
    def predict(self,history): return self._predict(history,'predict')
