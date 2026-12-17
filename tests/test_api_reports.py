import csv
import io
import json
from threading import RLock
from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.api.reports import ReportStore, csv_text
from src.api.errors import RequestError

class FakeService:
    lock = RLock()
    def model_info(self): return {'dataset':'FD001','research_only':True}
    def engine(self, i):
        if i!=38: raise RequestError(404,'Engine not found')
        return {'engine_id':i,'cycle':2,'Ensemble_RUL':56.39,'Health_Index':32.23}
    def engine_history(self,i): return [dict(self.engine(i),cycle=1),self.engine(i)]
    def sensor_history(self,i):
        self.engine(i)
        return {'engine_id':i,'history':[{'cycle':1,**{f'sensor_{j}':j for j in range(1,22)}}]}
    def fleet(self,capacity):
        if capacity is not None and capacity>1: raise RequestError(422,'Capacity exceeds fleet size')
        return {'summary':{'engines':1,'review_capacity':capacity},'engines':[{'engine_id':38,'Fleet_Rank':1,'Selected_For_Review':capacity==1}]}

@pytest.fixture
def api(tmp_path):
    store=ReportStore(tmp_path/'reports.sqlite3')
    return TestClient(create_app(FakeService(),store)),store

@pytest.mark.parametrize('body',[{'kind':'engine','engine_id':38},{'kind':'sensor','engine_id':38},{'kind':'fleet'},{'kind':'maintenance','capacity':0},{'kind':'maintenance','capacity':1},{'kind':'benchmark'}])
def test_generate_and_download(api,body,monkeypatch):
    c,store=api
    monkeypatch.setattr('src.api.reports.benchmark_snapshot',lambda:[{'Model':'Hybrid','MAE':12.6}])
    r=c.post('/api/v1/reports',json=body); assert r.status_code==201,r.text
    meta=r.json(); rid=meta['id']; assert 'data' not in meta and meta['research_only']
    detail=c.get('/api/v1/reports/'+rid).json(); assert detail['kind']==body['kind']
    assert c.get('/api/v1/reports').json()['reports']==[meta]
    assert c.get(f'/api/v1/reports/{rid}/download').json()==detail
    csv_r=c.get(f'/api/v1/reports/{rid}/download?format=csv'); assert csv_r.status_code==200
    assert list(csv.DictReader(io.StringIO(csv_r.text.lstrip('\ufeff'))))
    assert 'Research limitations' in c.get(f'/api/v1/reports/{rid}/print').text
    assert ReportStore(store.path).get(rid)==detail

@pytest.mark.parametrize('body',[{'kind':'engine'},{'kind':'fleet','engine_id':38},{'kind':'maintenance'},{'kind':'maintenance','capacity':-1},{'kind':'sensor','engine_id':True},{'kind':'engine','engine_id':38,'title':' '},{'kind':'fleet','data':{}},{'kind':'benchmark','capacity':3}])
def test_validation(api,body): assert api[0].post('/api/v1/reports',json=body).status_code==422

def test_rename_delete(api):
    c,store=api; rid=c.post('/api/v1/reports',json={'kind':'engine','engine_id':38}).json()['id']
    before=store.get(rid)
    assert c.patch(f'/api/v1/reports/{rid}',json={'title':'<script>alert(1)</script>'}).status_code==200
    after=store.get(rid); assert {**before,'title':after['title']}==after
    p=c.get(f'/api/v1/reports/{rid}/print'); assert '<script>' not in p.text and '&lt;script&gt;' in p.text
    assert c.delete(f'/api/v1/reports/{rid}').status_code==204
    assert c.get(f'/api/v1/reports/{rid}').status_code==404
    assert c.get('/api/v1/reports').json()=={'reports':[]}

def test_failed_generation_not_saved(api):
    c,_=api; assert c.post('/api/v1/reports',json={'kind':'engine','engine_id':999}).status_code==404
    assert c.get('/api/v1/reports').json()=={'reports':[]}

def test_unknown_and_invalid_id(api):
    c,_=api; assert c.get('/api/v1/reports/'+str(uuid4())).status_code==404
    assert c.get('/api/v1/reports/../bad').status_code==404
    assert c.get('/api/v1/reports/not-uuid').status_code==422

def test_csv_formula_escape():
    assert "'=1+1" in csv_text({'kind':'benchmark','data':{'metrics':[{'Model':'=1+1'}]}})

def test_metadata_no_mutation(api):
    c,store=api; rid=c.post('/api/v1/reports',json={'kind':'maintenance','capacity':0}).json()['id']
    c.post('/api/v1/reports',json={'kind':'maintenance','capacity':1})
    assert store.get(rid)['data']['engines'][0]['Selected_For_Review'] is False
