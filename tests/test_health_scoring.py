import pandas as pd
import pytest
from src.health_scoring.scoring import score,WEIGHTS
from src.health_scoring.inference import HealthInferenceEngine
def frame(): return pd.DataFrame(dict(engine_id=[1,2],cycle=[1,1],Ensemble_RUL=[175.,0.],RUL_Lower=[175.,0.],Anomaly_Score=[.4,1.],Anomaly_Threshold=[.5,.5]))
@pytest.mark.parametrize('h',WEIGHTS)
def test_endpoints(h): assert score(frame(),h).Health_Index.tolist()==pytest.approx([100,0])
def test_invalid():
    d=frame(); d.loc[0,'RUL_Lower']=180
    with pytest.raises(ValueError): score(d)
def test_monotonic():
    d=frame(); d.loc[0,'Anomaly_Score']=.8
    assert score(d,'H2').Health_Index.iloc[0]<score(frame(),'H2').Health_Index.iloc[0]
def test_integration():
    class U:
        def predict_latest(self,h,coverage): return frame().drop(columns=['Anomaly_Score','Anomaly_Threshold'])
    class A:
        def predict_latest(self,h): return frame()[['engine_id','cycle','Anomaly_Score','Anomaly_Threshold']]
    assert len(HealthInferenceEngine('H2',U(),A()).predict_latest(None))==2

def test_h6_cap():
    d=frame(); d.loc[0,'Ensemble_RUL']=20; d.loc[0,'RUL_Lower']=10
    result=score(d)
    assert (result.Health_Index<=result.RUL_Health).all()
    assert result.Health_Status.iloc[0]=='Critical'
    assert (result.Health_Configuration=='H6').all()
def test_h6_penalty():
    d=frame(); d.loc[0,'Anomaly_Score']=.9
    assert score(d).Health_Index.iloc[0]<score(frame()).Health_Index.iloc[0]
