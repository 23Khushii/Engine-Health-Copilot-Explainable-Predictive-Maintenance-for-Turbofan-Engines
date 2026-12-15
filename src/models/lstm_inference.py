"""CPU inference for the frozen FD001 LSTM (trusted artifacts only)."""
import json
from pathlib import Path
import numpy as np
import torch
from .lstm_model import LSTMRegressor
from .lstm_training import predict
from .xgboost_inference import validate_inference_input, validate_prediction_output
from src.preprocessing.sequence_artifacts import load_pipeline

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["engine_id", "cycle"]

class LSTMInferenceEngine:
    def __init__(self, model_dir=ROOT / "models/FD001/final_lstm"):
        folder = Path(model_dir)
        self.metadata = json.loads((folder / "model_metadata.json").read_text())
        m = self.metadata
        self.pipeline = load_pipeline(folder / "preprocessing.joblib")
        ck = torch.load(folder / "lstm_model.pt", map_location="cpu", weights_only=True)
        for key in ("input_size", "hidden_size", "num_layers", "dropout", "target_scale"):
            if ck[key] != m[key]:
                raise ValueError(f"Checkpoint metadata mismatch: {key}")
        self.rul_cap = m["rul_cap"]
        if (self.pipeline.rul_cap != self.rul_cap or
            self.pipeline.sequence_length != m["sequence_length"] or
            self.pipeline.feature_mode != m["feature_mode"] or
            self.pipeline.scaler.n_features_in_ != m["input_size"] or
            list(self.pipeline.scaler.feature_names_in_) != self.pipeline.feature_columns or
            ck["epoch"] != m["epochs"] or not np.isfinite(m["target_scale"]) or
            m["target_scale"] <= 0 or self.rul_cap <= 0):
            raise ValueError("Incompatible LSTM artifacts")
        self.model = LSTMRegressor(**{k: ck[k] for k in ("input_size", "hidden_size", "num_layers", "dropout")})
        self.model.load_state_dict(ck["model_state"])
        self.model.eval()

    def _predict(self, raw_df, latest):
        history = validate_inference_input(raw_df)
        points = history.groupby("engine_id", sort=True).tail(1)[KEYS] if latest else history[KEYS]
        outputs = []
        # Bound sequence allocation for long histories.
        for start in range(0, len(points), 1024):
            batch = self.pipeline.transform(history, points=points.iloc[start:start+1024], complete_lifetimes=False)
            raw = predict(self.model, batch, "cpu") * self.metadata["target_scale"]
            result = batch.keys.copy()
            result["Raw_Predicted_RUL"] = raw.astype(np.float64)
            result["Predicted_RUL"] = validate_prediction_output(raw, len(result), self.rul_cap)
            outputs.append(result)
        import pandas as pd
        return pd.concat(outputs, ignore_index=True)

    def predict(self, raw_df):
        return self._predict(raw_df, False)

    def predict_latest(self, raw_df):
        return self._predict(raw_df, True)

    def predict_engine(self, raw_df, engine_id):
        from .hybrid_inference import select_engine
        return self.predict_latest(select_engine(raw_df, engine_id))

    def get_model_info(self):
        return {**self.metadata, "inference_device": "cpu"}
