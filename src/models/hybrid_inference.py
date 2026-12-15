"""Frozen static fusion; disagreement is not calibrated uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from .xgboost_inference import XGBoostInferenceEngine, validate_inference_input
from .lstm_inference import LSTMInferenceEngine

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["engine_id", "cycle"]

def select_engine(raw_df, engine_id):
    if isinstance(engine_id, (bool, np.bool_)) or not isinstance(engine_id, (int, np.integer)) or engine_id <= 0:
        raise ValueError("Engine ID must be a positive integer")
    history = validate_inference_input(raw_df)
    selected = history.loc[history.engine_id == engine_id].copy()
    if selected.empty:
        raise ValueError("Engine not found")
    return selected

def fuse_predictions(xgb, lstm, expected_keys, rul_cap=175):
    expected = expected_keys[KEYS].sort_values(KEYS).reset_index(drop=True)
    result = expected.copy()
    for frame, name in ((xgb, "XGBoost_RUL"), (lstm, "LSTM_RUL")):
        ordered = frame.sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered[KEYS], expected, check_dtype=False)
        values = ordered.Predicted_RUL.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or (values < 0).any() or (values > rul_cap).any():
            raise ValueError("Invalid component predictions")
        result[name] = values
    result["Ensemble_RUL"] = .55 * result.XGBoost_RUL + .45 * result.LSTM_RUL
    result["Model_Disagreement"] = (result.XGBoost_RUL - result.LSTM_RUL).abs()
    return result

class HybridInferenceEngine:
    def __init__(self, model_root=ROOT / "models/FD001", config_path=ROOT / "configs/hybrid_final.yaml"):
        cfg = yaml.safe_load(Path(config_path).read_text())
        if cfg != {"dataset": "FD001", "rul_cap": 175, "xgboost_weight": .55, "lstm_weight": .45}:
            raise ValueError("Configuration differs from frozen selection")
        self.config = cfg
        root = Path(model_root)
        self.xgboost = XGBoostInferenceEngine(root / "final_xgboost")
        self.lstm = LSTMInferenceEngine(root / "final_lstm")
        if any(m.rul_cap != 175 or m.metadata["dataset"] != "FD001" for m in (self.xgboost, self.lstm)):
            raise ValueError("Incompatible component models")

    def _predict(self, raw_df, latest):
        history = validate_inference_input(raw_df)
        keys = history.groupby("engine_id", sort=True).tail(1)[KEYS] if latest else history[KEYS]
        method = "predict_latest" if latest else "predict"
        return fuse_predictions(getattr(self.xgboost, method)(history), getattr(self.lstm, method)(history), keys)

    def predict(self, raw_df):
        return self._predict(raw_df, False)

    def predict_latest(self, raw_df):
        return self._predict(raw_df, True)

    def predict_engine(self, raw_df, engine_id):
        return self.predict_latest(select_engine(raw_df, engine_id))

    def get_model_info(self):
        return {**self.config, "xgboost": self.xgboost.get_model_info(), "lstm": self.lstm.get_model_info()}
