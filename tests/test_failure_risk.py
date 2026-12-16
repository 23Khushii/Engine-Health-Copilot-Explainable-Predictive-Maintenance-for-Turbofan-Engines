import pandas as pd
import numpy as np
import pytest
from src.failure_risk.scoring import score,METHODS
from src.failure_risk.inference import FailureRiskInferenceEngine
@pytest.fixture
def frame():
    return pd.DataFrame(dict(engine_id=[1,2,3],cycle=[30]*3,Ensemble_RUL=[5,30,100],RUL_Lower=[0,20,80],RUL_Upper=[10,40,120],Anomaly_Health=[50,80,100],Health_Index=[2,15,50],Persistent_Alert=[True,False,False]))
@pytest.mark.parametrize('method',METHODS)
def test_bounds_and_horizons(frame,method):
    a=score(frame,method)[['Risk_10','Risk_25','Risk_50']].to_numpy(); assert ((a>=0)&(a<=100)).all(); assert (np.diff(a,axis=1)>=-1e-10).all(); assert a[0,2]==100 and a[2,2]==0

def test_invalid(frame):
    frame.loc[0,'RUL_Lower']=20
    with pytest.raises(ValueError): score(frame)
def test_inference(frame):
    class Mock:
        def predict_latest(self,history): return frame
    assert len(FailureRiskInferenceEngine(health=Mock()).predict_latest(None))==3


def test_default(frame):
    assert score(frame).Risk_Method.eq('R2').all()

def test_categories(frame):
    s=score(frame)
    assert s.Risk_Category_50.tolist()==['Critical','Critical','Minimal']

def test_anomaly_boost(frame):
    a=score(frame,'R2'); b=score(frame,'R1')
    assert (a.Risk_25>=b.Risk_25).all()
    assert a.Risk_25.iloc[1]>b.Risk_25.iloc[1]

def test_degenerate_interval(frame):
    frame.loc[0,['Ensemble_RUL','RUL_Lower','RUL_Upper']]=10
    assert score(frame).Risk_10.iloc[0]==100
