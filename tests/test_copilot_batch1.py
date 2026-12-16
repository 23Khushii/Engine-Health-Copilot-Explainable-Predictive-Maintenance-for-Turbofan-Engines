import json
import pytest
from src.copilot.evaluation.metrics import score
from src.copilot.evaluation.question_bank import build
from src.copilot.ingestion import ingest
from src.copilot.llm_client import ask

@pytest.mark.parametrize('text,expected,result',[('{"answer":3.99}',4,(True,True)),('{"answer":"unknown"}','unknown',(True,True)),('{"answer":true}',1,(False,False)),('{"answer":NaN}',1,(False,False)),('bad',1,(False,False)),('{"answer":2}',1,(True,False)),('{"answer":"1"}',1,(True,False)),('{"answer":1,"extra":2}',1,(False,False))])
def test_score(text,expected,result): assert score(text,expected)==result

def test_bank(tmp_path):
    p=tmp_path/'report.json'; p.write_text(json.dumps({'engines':[{'engine_id':i,'Fleet_Rank':i,'Ensemble_RUL':i+.1,'Health_Index':i,'Risk_25':0,'Maintenance_Priority':'Routine'} for i in range(1,12)]})); cases=build(p); assert len(cases)==60; assert len({c['id'] for c in cases})==60

def test_ingest(tmp_path):
    (tmp_path/'x_model_card.md').write_text('abc\ndef\nghi'); (tmp_path/'ignore.md').write_text('ignore'); chunks=ingest(tmp_path,8,2); assert len(chunks)==2; assert chunks==ingest(tmp_path,8,2); assert chunks[0]['start_line']==1; assert chunks[1]['end_line']==3

def test_invalid_model():
    with pytest.raises(ValueError): ask('invalid',{},'question')
