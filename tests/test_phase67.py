import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app
from src.api.errors import RequestError
from tests.test_copilot_v2 import session
from src.copilot.ingestion import ingest

@pytest.mark.parametrize('q',['Is it helpful?','Is it useful?','How is it useful?','Is this copilot helpful?','Is the copilot helpful?','Are you helpful?','Why should I use this copilot?','What is the purpose of this copilot?'])
def test_intro_followups(q):
    s=session();s.answer('Hello');r=s.answer(q);assert r['status']=='ok' and r['intent']=='greeting' and not r['sources'];assert s.copilot.retriever.calls==0

def test_no_intro_ambiguous():
    assert session().answer('Is it helpful?')['status']=='clarify'

def test_engine_focus_not_overridden():
    s=session();s.answer('Assess TF-081');s.answer('Hello');assert s.answer('What is its RUL?')['facts']['engines'][0]['engine_id']==81

def test_chunk_provenance(tmp_path):
    text=' '.join(['repeated sentence about engines.']*100);(tmp_path/'x_model_card.md').write_text(text)
    chunks=ingest(tmp_path,200,50)
    assert all(c['text'] in text and len(c['text'])<=200 for c in chunks)
    assert all(not c['text'].lstrip().startswith(('epeated','entence','bout','ngines')) for c in chunks)
    assert len({c['id'] for c in chunks})==len(chunks)

def test_benchmark_endpoint(monkeypatch):
    monkeypatch.setattr('src.api.benchmark.benchmark_data',lambda:{'dataset':'FD001','research_only':True,'metrics':[],'predictions':[]})
    r=TestClient(create_app()).get('/api/v1/benchmark');assert r.status_code==200 and r.json()['research_only']

def test_benchmark_unavailable(monkeypatch):
    def fail():raise RequestError(503,'Missing benchmark')
    monkeypatch.setattr('src.api.benchmark.benchmark_data',fail)
    assert TestClient(create_app()).get('/api/v1/benchmark').status_code==503

def test_evaluation_has_100_cases():
    from src.copilot.evaluation.phase67 import cases
    groups=cases({i:{'cycle':1,'rul':1.0} for i in range(1,101)})
    assert sum(len(rows) for _,rows in groups)==100
