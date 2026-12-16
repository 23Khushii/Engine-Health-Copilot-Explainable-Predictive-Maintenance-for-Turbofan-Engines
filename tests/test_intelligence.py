import json
import pandas as pd
import pytest
from src.intelligence.engine import HealthIntelligenceEngine
from src.intelligence.validation import validate_output
from src.intelligence.serialization import records

@pytest.fixture
def data():
    return pd.DataFrame(dict(engine_id=[1,2],cycle=[1,1],XGBoost_RUL=[8.,100.],LSTM_RUL=[8.,100.],Ensemble_RUL=[8.,100.],RUL_Lower=[2.,60.],RUL_Upper=[14.,140.],Health_Index=[4.,55.],Health_Configuration=['H6']*2,Risk_Method=['R2']*2,Target_Coverage=[.9]*2,Risk_10=[60.,0.],Risk_25=[90.,0.],Risk_50=[100.,0.],Persistent_Alert=[True,False]))

@pytest.fixture
def engine(monkeypatch,data):
    class Fake:
        calls=0
        def predict_latest(self,h):
            self.calls+=1
            return data[data.engine_id.isin(h.engine_id)].copy()
        predict=predict_latest
    def history(h,engine_id=None):
        return h if engine_id is None else h[h.engine_id==engine_id]
    monkeypatch.setattr(HealthIntelligenceEngine,'_history',staticmethod(history))
    return HealthIntelligenceEngine(risk=Fake())

def test_fleet(engine,data):
    f=engine.assess_fleet(data,1); assert f.engine_id.tolist()==[1,2]; assert f.Selected_For_Review.sum()==1; assert engine._risk.calls==1; assert engine._explainer is None

def test_engine(engine,data):
    assert engine.assess_engine(data,2)['engine_id']==2

def test_history(engine,data):
    assert len(engine.get_engine_history(data,1))==1

def test_export(engine,data,tmp_path):
    f=engine.assess_fleet(data,0); p=tmp_path/'report.json'; r=engine.export_report(f,p); assert json.loads(p.read_text())==r; assert r['summary']['urgent_not_selected']==1

def test_no_capacity(engine,data):
    assert engine.get_fleet_summary(engine.assess_fleet(data))['review_capacity'] is None

@pytest.mark.parametrize('column,value',[('Risk_10',101),('Ensemble_RUL',9),('Health_Configuration','H0'),('RUL_Upper',1)])
def test_invalid(data,column,value):
    bad=data.copy(); bad.loc[0,column]=value
    with pytest.raises(ValueError): validate_output(bad,data)

def test_key_mismatch(data):
    with pytest.raises(AssertionError): validate_output(data.iloc[:1],data)

def test_nonfinite(data):
    with pytest.raises(ValueError): records(pd.DataFrame({'x':[float('inf')]}))
