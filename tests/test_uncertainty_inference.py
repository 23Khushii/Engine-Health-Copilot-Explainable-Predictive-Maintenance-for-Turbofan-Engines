import pandas as pd
import pytest
from src.uncertainty.inference import UncertaintyInferenceEngine

def frame():
    return pd.DataFrame(dict(engine_id=[1,2,3],cycle=[1,1,1],XGBoost_RUL=[0,50,175],LSTM_RUL=[0,50,175],Ensemble_RUL=[0,50,175]))

def test_bounds():
    e=UncertaintyInferenceEngine(); r=e.from_predictions(frame()); assert r.RUL_Lower.iloc[0]==0; assert r.RUL_Upper.iloc[-1]>175

def test_nested():
    e=UncertaintyInferenceEngine(); a=e.from_predictions(frame(),.8); b=e.from_predictions(frame(),.95); assert (b.RUL_Lower<=a.RUL_Lower).all(); assert (b.RUL_Upper>=a.RUL_Upper).all()

def test_invalid():
    e=UncertaintyInferenceEngine(); f=frame(); f.loc[0,'Ensemble_RUL']=10
    with pytest.raises(ValueError): e.from_predictions(f)
    with pytest.raises(ValueError): e.from_predictions(frame(),.99)

def test_integration():
    class Fake:
        def predict_latest(self, raw): return frame()
    assert len(UncertaintyInferenceEngine(hybrid=Fake()).predict_latest(None))==3
