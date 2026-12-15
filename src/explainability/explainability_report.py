"""Descriptive explanations on training histories, not independent validation."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import shap
from .shap_engine import ShapEngine, KEYS
from .sensor_aggregation import aggregate_sensors, global_importance
from .hybrid_explainer import reconcile
from src.preprocessing.data_loader import load_dataset
from src.models.hybrid_inference import HybridInferenceEngine

def main():
    out = Path('reports/FD001/explainability'); out.mkdir(parents=True,exist_ok=True)
    history = load_dataset('FD001','train')
    engine = ShapEngine()
    # Five retrospective stages per engine; preprocessing always sees full prefix.
    s, x, v = engine.explain(history, latest=True)
    for name, frame in [('latest_summary',s),('latest_features',pd.concat([s[KEYS],x],axis=1)),('latest_shap',pd.concat([s[KEYS],v],axis=1)),('latest_sensor_shap',pd.concat([s[KEYS],aggregate_sensors(v)],axis=1))]:
        frame.to_csv(out/f'{name}.csv',index=False)
    # Use one observation at each of five lifetime fractions, without future features.
    samples=[]; feats=[]; vals=[]
    for fraction in (.2,.4,.6,.8,1.):
        cutoff=(history.groupby('engine_id').cycle.transform('max')*fraction).astype(int).clip(lower=1)
        a,b,c=engine.explain(history.loc[history.cycle<=cutoff])
        samples.append(a.assign(Stage=fraction)); feats.append(b); vals.append(c)
    a=pd.concat(samples,ignore_index=True); b=pd.concat(feats,ignore_index=True); c=pd.concat(vals,ignore_index=True)
    a.to_csv(out/'stage_summary.csv',index=False)
    pd.concat([a[KEYS+['Stage']],c],axis=1).to_csv(out/'stage_shap.csv',index=False)
    for name, data in [('feature',c),('sensor',aggregate_sensors(c))]:
        imp=global_importance(data); imp.to_csv(out/f'{name}_importance.csv',index=False)
        imp.head(15).iloc[::-1].plot.barh(x='Feature',y='Mean_Absolute_SHAP',legend=False,figsize=(9,6)); plt.tight_layout(); plt.savefig(out/f'{name}_importance.png',dpi=160); plt.close()
    exp=shap.Explanation(values=c.to_numpy(),base_values=a.Base_RUL.to_numpy(),data=b.to_numpy(),feature_names=list(b.columns))
    shap.plots.beeswarm(exp,max_display=15,show=False); plt.tight_layout(); plt.savefig(out/'beeswarm.png',dpi=160); plt.close()
    shap.plots.waterfall(exp[0],max_display=12,show=False); plt.tight_layout(); plt.savefig(out/'waterfall.png',dpi=160); plt.close()
    one=history.loc[history.engine_id==1]; t,_,tv=engine.explain(one,latest=False)
    ts=aggregate_sensors(tv); pd.concat([t,ts],axis=1).to_csv(out/'engine_1_temporal.csv',index=False)
    top=global_importance(ts).Feature.head(5); ts.set_index(t.cycle)[list(top)].plot(figsize=(10,5)); plt.ylabel('Signed SHAP (cycles)'); plt.tight_layout(); plt.savefig(out/'temporal.png',dpi=160); plt.close()
    h,w=reconcile(s,v,HybridInferenceEngine().predict_latest(history)); h.to_csv(out/'hybrid_reconciliation.csv',index=False); pd.concat([h[KEYS],w],axis=1).to_csv(out/'hybrid_weighted_shap.csv',index=False)
    print('Latest engines:',len(s),'Stage observations:',len(a),'Temporal observations:',len(t))
    print('Maximum raw reconstruction error:',(a.Raw_RUL-a.Reconstructed_RUL).abs().max())
    print('Maximum hybrid reconstruction error:',(h.Hybrid_RUL-h.Reconstructed_Hybrid).abs().max())
    print(global_importance(aggregate_sensors(c)).head(10).to_string(index=False))
if __name__=='__main__': main()
