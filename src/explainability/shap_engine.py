"""TreeSHAP on the frozen raw XGBoost output; clipping is explicit."""
from pathlib import Path
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from src.models.xgboost_inference import XGBoostInferenceEngine

ROOT = Path(__file__).resolve().parents[2]
KEYS = ['engine_id', 'cycle']

class ShapEngine:
    def __init__(self, model_dir=ROOT/'models/FD001/final_xgboost'):
        self.inference = XGBoostInferenceEngine(model_dir)
        self.model = xgb.XGBRegressor()
        self.model.load_model(str(Path(model_dir)/'xgboost_model.json'))
        self.explainer = shap.TreeExplainer(self.model, feature_perturbation='tree_path_dependent', model_output='raw')

    def explain(self, history, latest=True, batch_size=128):
        if batch_size < 1:
            raise ValueError('Positive batch size required')
        processed, features = self.inference.transform_input(history)
        keys = processed[KEYS].reset_index(drop=True)
        features = features.reset_index(drop=True)
        if latest:
            idx = keys.groupby('engine_id').tail(1).index
            keys, features = keys.loc[idx].reset_index(drop=True), features.loc[idx].reset_index(drop=True)
        values, bases = [], []
        for start in range(0, len(features), batch_size):
            exp = self.explainer(features.iloc[start:start+batch_size], check_additivity=False)
            values.append(np.asarray(exp.values, dtype=float))
            bases.append(np.asarray(exp.base_values, dtype=float).reshape(-1))
        contributions = pd.DataFrame(np.concatenate(values), columns=features.columns)
        base = np.concatenate(bases)
        raw = self.model.predict(features).astype(float)
        reconstructed = base + contributions.sum(axis=1).to_numpy()
        if not np.isfinite(contributions.to_numpy()).all() or not np.isfinite(base).all():
            raise ValueError('Nonfinite explanation')
        np.testing.assert_allclose(reconstructed, raw, atol=.001, rtol=1e-5)
        expected = self.inference.predict_latest(history) if latest else self.inference.predict(history)
        expected = expected.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(keys, expected[KEYS], check_dtype=False)
        np.testing.assert_allclose(raw, expected.Raw_Predicted_RUL, atol=.001, rtol=1e-5)
        summary = keys.assign(Base_RUL=base, Raw_RUL=raw, Reconstructed_RUL=reconstructed, Predicted_RUL=expected.Predicted_RUL.to_numpy())
        summary['Clipping_Adjustment'] = summary.Predicted_RUL-summary.Raw_RUL
        return summary, features, contributions
