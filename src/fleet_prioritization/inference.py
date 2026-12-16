from .ranking import rank,allocate
class FleetPrioritizationEngine:
    def __init__(self,method='P1',risk=None):
        if risk is None:
            from src.failure_risk.inference import FailureRiskInferenceEngine
            risk=FailureRiskInferenceEngine()
        self.risk=risk; self.method=method
    def predict_latest(self,history,capacity=None):
        result=rank(self.risk.predict_latest(history),self.method)
        return result if capacity is None else allocate(result,capacity)
