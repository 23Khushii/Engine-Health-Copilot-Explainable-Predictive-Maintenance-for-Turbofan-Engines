from pathlib import Path
import numpy as np
import pytest
from src.models.lstm_inference import LSTMInferenceEngine
from src.preprocessing.data_loader import load_dataset

@pytest.fixture(scope="module")
def engine():
    if not Path("models/FD001/final_lstm/lstm_model.pt").is_file():
        pytest.skip("Local trained artifacts required")
    return LSTMInferenceEngine()

@pytest.fixture(scope="module")
def history():
    if not Path("data/raw/train_FD001.txt").is_file():
        pytest.skip("Local dataset required")
    df = load_dataset("FD001", "train")
    return df.loc[df.engine_id.isin([1, 2]) & (df.cycle <= 80)]

def test_predictions(engine, history):
    p = engine.predict(history)
    assert len(p) == len(history)
    assert p.Predicted_RUL.between(0, 175).all()
    assert np.isfinite(p.Raw_Predicted_RUL).all()
    latest = engine.predict_latest(history)
    np.testing.assert_allclose(latest.Predicted_RUL, p.groupby("engine_id").tail(1).Predicted_RUL, atol=.001, rtol=0)

def test_causality(engine, history):
    prefix = history.loc[history.cycle <= 40]
    a = engine.predict(prefix)
    b = engine.predict(history).query("cycle <= 40")
    np.testing.assert_allclose(a.Predicted_RUL, b.Predicted_RUL, atol=.001, rtol=0)

def test_invalid(engine, history):
    with pytest.raises(ValueError):
        engine.predict(history.drop(columns="sensor_2"))
    with pytest.raises(ValueError):
        engine.predict(history.query("cycle > 1"))

def test_single(engine, history):
    a = engine.predict_engine(history, 1)
    b = engine.predict_latest(history).query("engine_id == 1")
    np.testing.assert_allclose(a.Predicted_RUL, b.Predicted_RUL, atol=.001, rtol=0)
