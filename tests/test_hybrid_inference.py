from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.models.hybrid_inference import fuse_predictions, HybridInferenceEngine
from src.preprocessing.data_loader import load_dataset

def test_fusion():
    keys = pd.DataFrame({"engine_id": [1, 2], "cycle": [3, 4]})
    a = keys.assign(Predicted_RUL=[10., 100.])
    b = keys.assign(Predicted_RUL=[20., 80.]).iloc[::-1]
    result = fuse_predictions(a, b, keys)
    np.testing.assert_allclose(result.Ensemble_RUL, [14.5, 91.])
    np.testing.assert_allclose(result.Model_Disagreement, [10., 20.])

@pytest.mark.parametrize("value", [-1, 176, np.nan, np.inf])
def test_invalid_prediction(value):
    keys = pd.DataFrame({"engine_id": [1], "cycle": [1]})
    with pytest.raises(ValueError):
        fuse_predictions(keys.assign(Predicted_RUL=value), keys.assign(Predicted_RUL=1.), keys)

def test_missing_key():
    keys = pd.DataFrame({"engine_id": [1], "cycle": [1]})
    a = keys.assign(Predicted_RUL=1.)
    with pytest.raises(AssertionError):
        fuse_predictions(a, a.iloc[:0], keys)

def test_official_reproduction():
    required = ["models/FD001/final_lstm/lstm_model.pt", "models/FD001/final_xgboost/xgboost_model.json", "data/raw/test_FD001.txt", "reports/FD001/official_test/predictions.csv"]
    if not all(Path(p).is_file() for p in required):
        pytest.skip("Local benchmark artifacts required")
    engine = HybridInferenceEngine()
    result = engine.predict_latest(load_dataset("FD001", "test"))
    reference = pd.read_csv(required[-1]).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(result[["engine_id", "cycle"]], reference[["engine_id", "cycle"]], check_dtype=False)
    for column in ("XGBoost_RUL", "LSTM_RUL", "Ensemble_RUL"):
        np.testing.assert_allclose(result[column], reference[column], atol=.001, rtol=0)
