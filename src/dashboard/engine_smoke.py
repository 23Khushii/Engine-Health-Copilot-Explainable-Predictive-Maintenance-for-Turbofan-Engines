"""Live frontend contract checks; requires the local API, not Streamlit."""
import json
import math
from pathlib import Path
from time import perf_counter
from .client import ApiClient,DashboardError
from .engine import load_engine,parse_explanation,assessment_json,history_csv,top_attributions
from .engine_charts import rul_chart,health_history_chart,anomaly_chart,risk_history_chart,attribution_chart,decomposition_chart
from .fleet import parse_fleet


def main():
    c=ApiClient();results=[]
    def check(name,fn):
        t=perf_counter()
        try:
            fn();r={'name':name,'passed':True,'seconds':perf_counter()-t}
        except Exception as exc:
            r={'name':name,'passed':False,'seconds':perf_counter()-t,'error':str(exc)}
        results.append(r);print(r,flush=True)
    def engines():
        c.health();f=parse_fleet(c.fleet(0),0)
        assert len(f.frame)==100 and f.frame.engine_id.nunique()==100
    check('fleet engine selector',engines)
    for eid,cycle,rul in [(81,213,3.9991205),(34,203,4.0787136),(1,31,159.264008)]:
        def evaluate():
            s=load_engine(c,eid)
            assert s.latest['cycle']==cycle and len(s.history)==cycle
            assert math.isclose(s.latest['Ensemble_RUL'],rul,abs_tol=.001)
            assert json.loads(assessment_json(s))['engine_id']==eid
            assert len(history_csv(s))>0
            assert len(rul_chart(s).data)==5 and len(health_history_chart(s).data)==1
            assert len(anomaly_chart(s).data)==3 and len(risk_history_chart(s).data)==3
        check(f'engine {eid} history, charts and export',evaluate)
    def explanation():
        s=load_engine(c,81);e=parse_explanation(c.explain(81),s)
        assert top_attributions(e['feature_shap'],1)[0][0]=='sensor_4_rolling_mean'
        assert len(attribution_chart(e['feature_shap']).data)==1
        assert len(attribution_chart(e['sensor_shap']).data)==1
        assert len(decomposition_chart(e).data)==1
    check('engine 81 SHAP and hybrid reconciliation',explanation)
    def invalid():
        try: c.engine(999)
        except DashboardError as exc:
            assert '404' in str(exc);return
        raise AssertionError('Expected 404')
    check('invalid engine',invalid)
    report={'passed':sum(r['passed'] for r in results),'total':len(results),'scenarios':results}
    p=Path('reports/FD001/dashboard/engine_smoke.json');p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(f"{report['passed']}/{report['total']} passed: {p}");return 0 if report['passed']==report['total'] else 1

if __name__=='__main__':raise SystemExit(main())
