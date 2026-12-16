"""Frontend data-contract and chart tests, independent of Streamlit and trained models."""
import copy
import io

import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from src.dashboard.client import ApiClient, DashboardError
from src.dashboard.fleet import (PRIORITIES, csv_bytes, filter_fleet, parse_fleet,
                                  priority_counts, review_queue, unselected_urgent)
from src.dashboard.charts import priority_chart, health_chart
from src.api.main import create_app
from src.api.service import EngineService
from src.intelligence.engine import HealthIntelligenceEngine
from src.fleet_prioritization.ranking import rank


class FakeIntelligence(HealthIntelligenceEngine):
    def __init__(self):
        self.calls=0

    def assess_fleet(self, history, capacity=None):
        self.calls += 1
        rows=[]
        for engine_id, rul, lower, health, risks, alert in [
                (81,4.,0.,2.,(88.,100.,100.),True),
                (34,5.,0.,3.,(80.,100.,100.),True),
                (20,70.,55.,45.,(0.,0.,5.),False),
                (7,130.,85.,75.,(0.,0.,0.),False)]:
            rows.append(dict(engine_id=engine_id,cycle=20,Ensemble_RUL=rul,RUL_Lower=lower,RUL_Upper=rul+10,
                             Health_Index=health,Health_Status='Critical' if health<20 else ('Fair' if health<60 else 'Good'),
                             Risk_10=risks[0],Risk_25=risks[1],Risk_50=risks[2],Persistent_Alert=alert))
        return rank(pd.DataFrame(rows))


class InProcessTransport:
    """Translate frontend HTTP calls into actual API TestClient requests."""
    def __init__(self,c): self.c=c
    def get(self,url,params=None,timeout=None):
        from urllib.parse import urlparse
        return self.c.get(urlparse(url).path,params=params)


@pytest.fixture
def backend():
    intelligence=FakeIntelligence()
    service=EngineService(pd.DataFrame({'engine_id':[81,34,20,7]}),intelligence)
    with TestClient(create_app(service)) as c:
        yield ApiClient(transport=InProcessTransport(c)),intelligence


@pytest.fixture
def report(backend):
    return backend[0].fleet(1)


def test_health(backend):
    assert backend[0].health()['check']=='liveness'
    assert backend[1].calls==0


def test_fleet_contract(report):
    s=parse_fleet(report,1)
    assert s.summary['engines']==4
    assert s.frame.engine_id.tolist()==[81,34,20,7]
    assert s.summary['mean_rul']==52.25


@pytest.mark.parametrize('capacity',[0,1,2,4])
def test_capacity(backend,capacity):
    s=parse_fleet(backend[0].fleet(capacity),capacity)
    assert len(review_queue(s))==capacity
    assert len(unselected_urgent(s))==max(2-capacity,0)
    assert s.summary['review_capacity']==capacity


def test_backend_cache(backend):
    for cap in (0,4,1): parse_fleet(backend[0].fleet(cap),cap)
    assert backend[1].calls==1


def test_filters(report):
    s=parse_fleet(report,1)
    assert filter_fleet(s,['Immediate'],alerts_only=True).engine_id.tolist()==[81,34]
    assert filter_fleet(s,selected_only=True).engine_id.tolist()==[81]
    assert filter_fleet(s,engine_id=34).Fleet_Rank.tolist()==[2]
    assert filter_fleet(s,priorities=[]).empty
    assert len(s.frame)==4


def test_csv(report):
    s=parse_fleet(report,1)
    f=pd.read_csv(io.BytesIO(csv_bytes(filter_fleet(s,engine_id=34))))
    assert f.engine_id.tolist()==[34] and f.Fleet_Rank.tolist()==[2]
    assert f.Ensemble_RUL.tolist()==[5.]
    assert pd.read_csv(io.BytesIO(csv_bytes(filter_fleet(s,priorities=[])))).empty


def test_charts(report):
    s=parse_fleet(report,1)
    assert priority_counts(s).Engines.sum()==4
    fig=priority_chart(s)
    assert list(fig.data[0].y)==list(PRIORITIES)
    assert sum(fig.data[0].x)==4
    scatter=health_chart(s)
    assert sum(len(t.x) for t in scatter.data)==4
    assert scatter.layout.yaxis.title.text=='Health index / 100'


@pytest.mark.parametrize('field,value',[
    ('engine_id',34),('Fleet_Rank',2),('Health_Index',101),('RUL_Lower',9),
    ('Risk_10',float('nan')),('Risk_25',0),('Maintenance_Priority','Fake'),
    ('Selected_For_Review',False),('Persistent_Alert','true')])
def test_reject_invalid_rows(report,field,value):
    bad=copy.deepcopy(report);bad['engines'][0][field]=value
    with pytest.raises(DashboardError): parse_fleet(bad,1)


def test_reject_summary(report):
    report['summary']['mean_health']=999
    with pytest.raises(DashboardError,match='summary mean'):parse_fleet(report,1)


def test_reject_schema(report):
    report['schema_version']='2.0'
    with pytest.raises(DashboardError,match='schema'):parse_fleet(report,1)


@pytest.mark.parametrize('capacity',[-1,101,True,1.5])
def test_invalid_capacity(backend,capacity):
    with pytest.raises(DashboardError):backend[0].fleet(capacity)


def test_backend_http_error(backend):
    with pytest.raises(DashboardError,match='422'): backend[0].fleet(5)


@pytest.mark.parametrize('exc,message',[(requests.Timeout(),'timed out'),(requests.ConnectionError(),'Cannot reach')])
def test_network_error(exc,message):
    class Transport:
        def get(self,*args,**kwargs):raise exc
    with pytest.raises(DashboardError,match=message):ApiClient(transport=Transport()).health()


def test_bad_json():
    class Response:
        status_code=200
        def json(self):raise ValueError('bad JSON')
    class Transport:
        def get(self,*args,**kwargs):return Response()
    with pytest.raises(DashboardError,match='valid JSON'):ApiClient(transport=Transport()).health()
