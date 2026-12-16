from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score
from .ranking import rank,METHODS
ROOT=Path('reports/FD001'); OUT=ROOT/'fleet_prioritization'
CAPACITIES=(.05,.10,.20,.30)
def development():
    h=pd.read_csv(ROOT/'health_scoring/development_scores.csv').query("Health_Configuration == 'H6'")
    r=pd.read_csv(ROOT/'failure_risk/development_scores.csv').query("Method == 'R2'")
    keys=['engine_id','cycle','Fold','Actual_RUL']
    r=r.pivot(index=keys,columns='Horizon',values='Score').rename(columns=lambda x:f'Risk_{x}').reset_index()
    d=h.merge(r,on=keys,validate='one_to_one')
    if len(d)!=len(h) or len(d)!=len(r): raise ValueError('Unmatched observations')
    d=d.sort_values(['engine_id','cycle']); d['Scenario']=d.groupby('engine_id').cumcount()+1
    if not d.groupby('engine_id').size().eq(5).all(): raise ValueError('Expected five points per engine')
    return d

def evaluate(d,scenario):
    rows=[]
    for method in METHODS:
        s=rank(d,method); actual=s.Actual_RUL.to_numpy(); events=actual<=25
        relevance=1/(1+actual); scores=-s.Fleet_Rank.to_numpy()
        for fraction in CAPACITIES:
            k=max(1,int(np.ceil(len(s)*fraction))); tp=int(events[:k].sum())
            rows.append(dict(Scenario=scenario,Method=method,Capacity=fraction,K=k,Events=int(events.sum()),TP=tp,Precision=tp/k,Recall=tp/events.sum() if events.any() else np.nan,NDCG=ndcg_score(relevance[None,:],scores[None,:],k=k),Spearman=s.Fleet_Rank.corr(s.Actual_RUL,method='spearman'),Mean_RUL=actual[:k].mean()))
    return rows

def main():
    OUT.mkdir(parents=True,exist_ok=True); d=development(); rows=[]
    for scenario,g in d.groupby('Scenario'): rows.extend(evaluate(g,scenario))
    result=pd.DataFrame(rows); result.to_csv(OUT/'development_comparison.csv',index=False)
    summary=result.groupby(['Method','Capacity'],as_index=False)[['Precision','Recall','NDCG','Spearman','Mean_RUL']].mean(); summary.to_csv(OUT/'development_summary.csv',index=False); print(summary.to_string(index=False))
if __name__=='__main__': main()
