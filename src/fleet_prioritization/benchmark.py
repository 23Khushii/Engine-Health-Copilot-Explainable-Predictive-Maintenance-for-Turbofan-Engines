import pandas as pd
from .experiment import ROOT,OUT,evaluate
from .ranking import rank

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'failure_risk/official_scores.csv')
    s=rank(d); s.to_csv(OUT/'official_ranked_fleet.csv',index=False)
    m=pd.DataFrame(evaluate(d,'Official')); m=m[m.Method=='P1']; m.to_csv(OUT/'official_comparison.csv',index=False); print(m.to_string(index=False)); print(s.Maintenance_Priority.value_counts())
if __name__=='__main__': main()
