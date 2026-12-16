import json
import pytest
from src.copilot.retrieval import load_chunks, fingerprint, Retriever
from src.copilot.retrieval_evaluation import evaluate, CASES

C=dict(id='a',text='hello',source='docs/a.md',start_line=1,end_line=2)

def test_load(tmp_path):
    p=tmp_path/'chunks'; p.write_text(json.dumps(C)); assert load_chunks(p)==[C]
    p.write_text(json.dumps(C)+'\n'+json.dumps(C));
    with pytest.raises(ValueError): load_chunks(p)

def test_fingerprint():
    assert fingerprint([C])==fingerprint([dict(reversed(list(C.items())))])
    assert fingerprint([C])!=fingerprint([{**C,'text':'other'}])

class Fake:
    def __init__(self): self.rows=[]
    def get_or_create_collection(self,**kwargs): return self
    def count(self): return len(self.rows)
    def upsert(self,**kwargs): self.rows=list(zip(kwargs['ids'],kwargs['documents'],kwargs['metadatas']))
    def query(self,**kwargs):
        i,t,m=zip(*self.rows); return dict(ids=[i],documents=[t],metadatas=[m],distances=[[0.1]])

def test_retrieval():
    f=Fake(); calls=[]
    def embedding(texts,query=False): calls.append(query); return [[1.0]]*len(texts)
    r=Retriever([C],client=f,embedding=embedding)
    assert r.search('hello')[0]=={**C,'distance':.1}
    Retriever([C],client=f,embedding=embedding)
    assert calls==[False,True]
    with pytest.raises(ValueError): r.search('')
    with pytest.raises(ValueError): r.search('hello',0)

def test_evaluation():
    class R:
        def search(self,q,k): return [{'source':'docs/'+dict(CASES)[q]+'_model_card.md'}]
    assert evaluate(R())['summary']==dict(hit_at_1=1,hit_at_3=1,hit_at_5=1,mrr_at_5=1)
