"""Research-only orchestration of frozen FD001 inference modules."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.fleet_prioritization.ranking import rank, allocate
from .serialization import records
from .validation import validate_output
from .summary import fleet_summary

class HealthIntelligenceEngine:
    def __init__(self, risk=None, explainer=None):
        self._risk = risk
        self._explainer = explainer

    def _risk_engine(self):
        if self._risk is None:
            from src.failure_risk.inference import FailureRiskInferenceEngine
            self._risk = FailureRiskInferenceEngine()
        return self._risk

    @staticmethod
    def _history(history, engine_id=None):
        from src.models.xgboost_inference import validate_inference_input
        h = validate_inference_input(history)
        if engine_id is not None:
            if isinstance(engine_id, (bool, np.bool_)) or not isinstance(engine_id, (int, np.integer)) or engine_id <= 0:
                raise ValueError('Invalid engine ID')
            h = h[h.engine_id == engine_id].copy()
            if h.empty: raise ValueError('Engine not found')
        return h

    def _assess(self, h, latest=True):
        method = 'predict_latest' if latest else 'predict'
        result = getattr(self._risk_engine(), method)(h)
        return validate_output(result, h, latest)

    def assess_fleet(self, history, capacity=None):
        h = self._history(history)
        result = rank(self._assess(h), 'P1')
        return result if capacity is None else allocate(result, capacity)

    def assess_engine(self, history, engine_id):
        return records(self._assess(self._history(history, engine_id)))[0]

    def get_engine_history(self, history, engine_id):
        return self._assess(self._history(history, engine_id), False)

    def explain_engine(self, history, engine_id):
        from src.explainability.hybrid_explainer import reconcile
        from src.explainability.sensor_aggregation import aggregate_sensors
        h = self._history(history, engine_id)
        assessment = self._assess(h)
        if self._explainer is None:
            from src.explainability.shap_engine import ShapEngine
            self._explainer = ShapEngine()
        summary, features, values = self._explainer.explain(h)
        hybrid, weighted = reconcile(summary, values, assessment)
        return {'assessment': records(assessment)[0], 'xgboost': records(summary)[0],
                'feature_values': records(features)[0], 'feature_shap': records(values)[0],
                'sensor_shap': records(aggregate_sensors(values))[0],
                'hybrid': records(hybrid)[0], 'weighted_feature_shap': records(weighted)[0],
                'limitation': 'XGBoost attribution only; LSTM contribution is output-level, not feature attribution or physical causation.'}

    def get_fleet_summary(self, fleet):
        return fleet_summary(fleet)

    def get_model_info(self):
        return {'dataset':'FD001','xgboost_weight':.55,'lstm_weight':.45,'uncertainty':'U2','target_coverage':.9,'health':'H6','risk':'R2','ranking':'P1','research_only':True}

    def export_report(self, fleet, path=None):
        report = {'schema_version':'1.0','configuration':self.get_model_info(), 'summary':self.get_fleet_summary(fleet), 'engines':records(fleet), 'limitations':['Research prototype; not certified maintenance guidance.','Risk scores are not probabilities.','Intervals have no formal coverage guarantee.','Ranking is not a maintenance schedule.']}
        if path is not None:
            Path(path).write_text(json.dumps(report, allow_nan=False, indent=2), encoding='utf-8')
        return report
