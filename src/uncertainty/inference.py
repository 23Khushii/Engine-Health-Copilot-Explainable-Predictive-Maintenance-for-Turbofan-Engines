"""Empirical U2 intervals for the frozen FD001 hybrid; no coverage guarantee."""
import json
from pathlib import Path
import numpy as np
from .calibration import intervals, LEVELS
ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'reports/FD001/uncertainty/final_calibration.json'
class UncertaintyInferenceEngine:
    def __init__(self, calibration_path=DEFAULT, hybrid=None):
        self.artifact=json.loads(Path(calibration_path).read_text())
        a=self.artifact
        if a['dataset']!='FD001' or a['method']!='U2' or a['weights']!=[.55,.45] or a['boundaries']!=[50,100] or a['guarantee'] is not False or a['default_coverage']!=.9:
            raise ValueError('Incompatible calibration')
        previous=np.zeros((4,2))
        for c in LEVELS:
            b=a['calibrations'][str(int(c*100))]
            w=np.asarray([b['widths']]+[b['groups'][str(i)] for i in range(3)],float)
            if b['method']!='U2' or b['coverage']!=c or w.shape!=(4,2) or not np.isfinite(w).all() or (w<previous).any() or (w[:,0]!=w[:,1]).any():
                raise ValueError('Invalid calibration widths')
            previous=w
        self.hybrid=hybrid
    def from_predictions(self, frame, coverage=.9):
        if coverage not in LEVELS: raise ValueError('Unsupported coverage')
        if frame.empty or frame.duplicated(['engine_id','cycle']).any(): raise ValueError('Invalid prediction keys')
        p,lo,hi=intervals(frame.XGBoost_RUL,frame.LSTM_RUL,self.artifact['calibrations'][str(int(coverage*100))])
        if not np.allclose(p,frame.Ensemble_RUL,atol=.001,rtol=0): raise ValueError('Hybrid prediction mismatch')
        result=frame.copy(); result['Target_Coverage']=coverage; result['RUL_Lower']=lo; result['RUL_Upper']=hi; result['Interval_Width']=hi-lo
        return result
    def _engine(self):
        if self.hybrid is None:
            from src.models.hybrid_inference import HybridInferenceEngine
            self.hybrid=HybridInferenceEngine()
        return self.hybrid
    def predict_latest(self, raw_df, coverage=.9):
        return self.from_predictions(self._engine().predict_latest(raw_df),coverage)
    def predict(self, raw_df, coverage=.9):
        return self.from_predictions(self._engine().predict(raw_df),coverage)
    def predict_engine(self, raw_df, engine_id, coverage=.9):
        return self.from_predictions(self._engine().predict_engine(raw_df,engine_id),coverage)
