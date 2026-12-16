import pandas as pd
import pytest
from src.copilot.assistant import Copilot, route, FIELDS

@pytest.mark.parametrize('q,expected',[('Compare engines 81 and 34',('compare',[81,34],0)),('Why is engine 81 critical?',('explain',[81],0)),('How has engine 81 degraded over time?',('history',[81],0)),('Which five engines need review first?',('ranking',[],5)),('Summarize the entire fleet',('fleet',[],0)),('How is uncertainty calculated?',('knowledge',[],0))])
def test_route(q,expected): assert route(q)==expected

class Engine:
    def assess_engine(self,h,i): return dict.fromkeys(FIELDS,1)|{'engine_id':i}
class Retrieval:
    def search(self,q,k): return [dict(id='a',source='doc',start_line=1,end_line=2,text='Evidence')]
def make(llm): return Copilot(pd.DataFrame({'engine_id':[81,34]}),Engine(),Retrieval(),llm)
def test_facts_bypass_llm():
    def fail(*a): raise AssertionError('LLM called')
    assert make(fail).answer('Compare engines 81 and 34')['facts']['engines'][1]['engine_id']==34
def test_missing(): assert make(None).answer('Assess engine 99')['status']=='clarify'
def test_knowledge(): assert make(lambda *a:{'text':'{"answer":"Evidence"}'}).answer('How is uncertainty calculated?')['status']=='unverified_narrative'
def test_bad_generation(): assert make(lambda *a:{'text':'bad'}).answer('How is uncertainty calculated?')['status']=='generation_failed'
