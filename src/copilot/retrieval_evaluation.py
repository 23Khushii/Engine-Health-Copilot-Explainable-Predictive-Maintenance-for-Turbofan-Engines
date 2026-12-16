"""Source-level development retrieval checks, not independent QA evaluation."""
import json
from statistics import mean
from .retrieval import Retriever, load_chunks, ROOT

CASES = [
('How is the isolation forest early life reference fitted?', 'anomaly_detection'),
('What are the limitations of SHAP feature attribution?', 'explainability'),
('What is the bounded anomaly boost in R2?', 'failure_risk'),
('How does P1 rank maintenance candidates?', 'fleet_prioritization'),
('What is the H6 health index formula?', 'health_scoring'),
('What are the static hybrid fusion weights?', 'hybrid'),
('What is the S75 sequence architecture?', 'lstm'),
('How are predicted RUL conditioned residual intervals calibrated?', 'uncertainty'),
('Which refinement trial and tree count are used by XGBoost?', 'xgboost'),
]

def evaluate(retriever):
    rows=[]
    for question, stem in CASES:
        expected=f'docs/{stem}_model_card.md'
        hits=retriever.search(question,5)
        rank=next((i for i,h in enumerate(hits,1) if h['source']==expected),None)
        rows.append(dict(question=question,expected_source=expected,rank=rank,hits=hits))
    summary={f'hit_at_{k}':mean(r['rank'] is not None and r['rank']<=k for r in rows) for k in (1,3,5)}
    summary['mrr_at_5']=mean(1/r['rank'] if r['rank'] else 0 for r in rows)
    return {'summary':summary,'cases':rows}

def main():
    result=evaluate(Retriever(load_chunks()))
    path=ROOT/'retrieval_evaluation.json'
    path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(result['summary']); print(path)
if __name__=='__main__': main()
