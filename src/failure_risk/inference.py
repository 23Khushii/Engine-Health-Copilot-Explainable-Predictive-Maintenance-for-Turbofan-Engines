from .scoring import score
class FailureRiskInferenceEngine:
    def __init__(self,method='R2',health=None):
        if health is None:
            from src.health_scoring.inference import HealthInferenceEngine
            health=HealthInferenceEngine()
        self.health=health; self.method=method
    def predict_latest(self,history): return score(self.health.predict_latest(history),self.method)
    def predict(self,history): return score(self.health.predict(history),self.method)
