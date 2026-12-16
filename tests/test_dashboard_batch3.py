"""Engine frontend tests using synthetic observations and actual API routes."""
import copy
import io
import json
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.api.service import EngineService
from src.dashboard.client import ApiClient,DashboardError
from src.dashboard.engine import (parse_engine,parse_explanation,load_engine,history_csv,assessment_json,top_attributions)
from src.dashboard.engine_charts import (rul_chart,health_history_chart,anomaly_chart,risk_history_chart,attribution_chart,decomposition_chart)


def row(cycle=3,engine_id=81):
    return dict(engine_id=engine_id,cycle=cycle,XGBoost_RUL=4.,LSTM_RUL=4.,Ensemble_RUL=4.,Model_Disagreement=0.,Target_Coverage=.9,RUL_Lower=0.,RUL_Upper=12.,Interval_Width=12.,Anomaly_Score=.63,Anomaly_Threshold=.52,Is_Anomalous=True,Persistent_Alert=cycle>=3,RUL_Health=4/175*100,Anomaly_Health=77.,Conservative_Health=0.,Health_Index=4/175*100,Health_Status='Critical',Health_Configuration='H6',Risk_10=88.,Risk_25=100.,Risk_50=100.,Risk_Category_10='Critical',Risk_Category_25='Critical',Risk_Category_50='Critical',Risk_Method='R2')


@pytest.fixture
def payload():
    return row(),dict(engine_id=81,observations=3,history=[row(i) for i in (1,2,3)])


@pytest.fixture
def snapshot(payload):return parse_engine(*payload,81)


@pytest.fixture
def explanation():
    raw={'sensor_4_rolling_mean':-4.,'sensor_4_initial_deviation':-1.,'cycle_scaled':-1.}
    return {'assessment':row(),'xgboost':dict(engine_id=81,cycle=3,Base_RUL=10.,Raw_RUL=4.,Reconstructed_RUL=4.,Predicted_RUL=4.,Clipping_Adjustment=0.),'feature_values':{k:1. for k in raw},'feature_shap':raw,'weighted_feature_shap':{k:.55*v for k,v in raw.items()},'sensor_shap':{'sensor_4':-5.,'cycle_scaled':-1.},'hybrid':dict(engine_id=81,cycle=3,Weighted_XGB_Baseline=5.5,Weighted_XGB_Clipping=0.,Weighted_LSTM_Output=1.8,Hybrid_RUL=4.,Reconstructed_Hybrid=4.),'limitation':'XGBoost attribution only; no physical causation.'}


def test_valid_snapshot(snapshot):
    assert snapshot.latest['engine_id']==81
    assert snapshot.history.cycle.tolist()==[1,2,3]


@pytest.mark.parametrize('field,value',[('engine_id',34),('cycle',True),('Ensemble_RUL',float('nan')),('RUL_Lower',5),('RUL_Upper',3),('Risk_10',101),('Risk_25',2),('Health_Status','Healthy'),('Target_Coverage',.95),('XGBoost_RUL',9),('Is_Anomalous',False),('Persistent_Alert','True'),('Model_Disagreement',1),('Risk_Category_10','Low'),('Interval_Width',10)])
def test_bad_assessment(payload,field,value):
    payload[0][field]=value
    with pytest.raises(DashboardError):parse_engine(*payload,81)


@pytest.mark.parametrize('change',['empty','wrong_count','mixed_engine','duplicate_cycle','reverse','latest_diff','wrong_id'])
def test_bad_history(payload,change):
    latest,h=payload
    if change=='empty': h['history']=[];h['observations']=0
    if change=='wrong_count':h['observations']=1
    if change=='mixed_engine':h['history'][0]['engine_id']=34
    if change=='duplicate_cycle':h['history'][1]['cycle']=1
    if change=='reverse':h['history'].reverse()
    if change=='latest_diff':h['history'][-1]['Risk_10']=90.
    if change=='wrong_id':h['engine_id']=34
    with pytest.raises(DashboardError):parse_engine(latest,h,81)


def test_small_numeric_difference(payload):
    payload[1]['history'][-1]['Risk_10']+=.00001
    assert parse_engine(*payload,81).latest['Risk_10']==88.


def test_exports(snapshot):
    assert json.loads(assessment_json(snapshot))==snapshot.latest
    assert pd.read_csv(io.BytesIO(history_csv(snapshot))).cycle.tolist()==[1,2,3]


def test_explanation(explanation,snapshot):
    assert parse_explanation(explanation,snapshot)['hybrid']['Hybrid_RUL']==4.
    assert top_attributions(explanation['feature_shap'],1)==[('sensor_4_rolling_mean',-4.)]


@pytest.mark.parametrize('part,key,value',[('hybrid','cycle',2),('hybrid','Hybrid_RUL',5.),('hybrid','Weighted_LSTM_Output',2.),('xgboost','Raw_RUL',10.),('feature_shap','sensor_4_rolling_mean',-3.),('weighted_feature_shap','sensor_4_rolling_mean',-3.),('sensor_shap','sensor_4',-4.),('feature_values','cycle_scaled',float('inf')),('assessment','Risk_10',99.)])
def test_bad_explanation(snapshot,explanation,part,key,value):
    explanation[part][key]=value
    with pytest.raises(DashboardError):parse_explanation(explanation,snapshot)


def test_charts(snapshot,explanation):
    fig=rul_chart(snapshot)
    assert len(fig.data)==5 and list(fig.data[0].y)==[0.,0.,0.] and fig.data[1].fill=='tonexty'
    assert list(fig.data[2].y)==snapshot.history.Ensemble_RUL.tolist()
    assert list(health_history_chart(snapshot).data[0].y)==snapshot.history.Health_Index.tolist()
    assert list(anomaly_chart(snapshot).data[2].x)==[3]
    assert len(risk_history_chart(snapshot).data)==3
    assert list(attribution_chart(explanation['feature_shap'],2).data[0].x)==[-4.,-1.]
    w=decomposition_chart(explanation,1).data[0]
    assert w.measure[-1]=='total' and math.isclose(sum(w.y),4.)
    # Serialization is exercised, not just construction.
    for f in (fig,health_history_chart(snapshot),anomaly_chart(snapshot),risk_history_chart(snapshot),attribution_chart(explanation['sensor_shap']),decomposition_chart(explanation)):
        assert json.loads(f.to_json())['data']


class SyntheticIntelligence:
    def assess_engine(self,h,engine_id):return row(engine_id=engine_id)
    def get_engine_history(self,h,engine_id):return pd.DataFrame([row(i,engine_id) for i in (1,2,3)])
    def explain_engine(self,h,engine_id):return self.explanation


class Transport:
    def __init__(self,client):self.client=client
    def get(self,url,params=None,timeout=None):
        from urllib.parse import urlparse
        return self.client.get(urlparse(url).path,params=params)


@pytest.fixture
def api(explanation):
    m=SyntheticIntelligence();m.explanation=explanation
    with TestClient(create_app(EngineService(pd.DataFrame({'engine_id':[81,34]}),m))) as c:
        yield ApiClient(transport=Transport(c))


def test_api_integration(api):
    s=load_engine(api,81);parse_explanation(api.explain(81),s)
    assert load_engine(api,34).latest['engine_id']==34


@pytest.mark.parametrize('value',[0,-1,True,'81',1.2])
def test_invalid_id(api,value):
    with pytest.raises(DashboardError):api.engine(value)


def test_unknown_engine(api):
    with pytest.raises(DashboardError,match='404'):api.engine(999)
