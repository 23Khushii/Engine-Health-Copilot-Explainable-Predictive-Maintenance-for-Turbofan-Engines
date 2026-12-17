"""Exercise live local report creation, exports and cleanup of only this run's records."""
import csv
import io
import json
from pathlib import Path
from uuid import uuid4
import httpx


def main():
    root = '/api/v1/reports'
    created, results = [], []
    prefix = 'Report smoke '+str(uuid4())[:8]
    with httpx.Client(base_url='http://127.0.0.1:8000',timeout=180) as client:
        def run(name, fn):
            try:
                fn(); results.append({'scenario':name,'passed':True}); print(name, 'PASS')
            except Exception as exc:
                results.append({'scenario':name,'passed':False,'error':str(exc)}); print(name, 'FAIL', exc)
        def get(path):
            r=client.get(path);r.raise_for_status();return r
        def generate(kind, **fields):
            r=client.post(root,json={'kind':kind,'title':prefix+' '+kind,**fields});r.raise_for_status();m=r.json();created.append(m['id']);d=get(root+'/'+m['id']).json();assert d['id']==m['id'] and d['kind']==kind and d['research_only'] is True
            assert get(root+'/'+m['id']+'/download').json()==d
            assert list(csv.DictReader(io.StringIO(get(root+'/'+m['id']+'/download?format=csv').text.lstrip('\ufeff'))))
            assert 'Research limitations' in get(root+'/'+m['id']+'/print').text
            return d
        def engine():
            d=generate('engine',engine_id=38)['data'];assert d['assessment']['engine_id']==38 and len(d['history'])==125 and abs(d['assessment']['Ensemble_RUL']-56.393918)<.001
        def sensor():
            d=generate('sensor',engine_id=38)['data'];assert len(d['channels'])==21 and len(d['history'])==125
        def fleet():
            d=generate('fleet')['data'];assert len(d['engines'])==100 and abs(d['summary']['mean_rul']-83.026225)<.001
        def maintenance():
            d=generate('maintenance',capacity=5)['data'];assert d['summary']['review_capacity']==5 and d['summary']['urgent_not_selected']==10
        def benchmark():
            rows=generate('benchmark')['data']['metrics'];assert len(rows)==9 and abs(next(r['RMSE'] for r in rows if r['Model']=='Hybrid_Ensemble' and r['Scope']=='Overall')-18.572968)<.001
        def rename():
            assert created; rid=created[0];before=get(root+'/'+rid).json();r=client.patch(root+'/'+rid,json={'title':prefix+' renamed'});r.raise_for_status();after=get(root+'/'+rid).json();assert after=={**before,'title':prefix+' renamed'}
        def listing():
            assert len(created)==5; ids={r['id'] for r in get(root).json()['reports']};assert set(created)<=ids
        def cleanup():
            for rid in created:
                r=client.delete(root+'/'+rid);r.raise_for_status()
                assert client.get(root+'/'+rid).status_code==404
        try:
            for name,fn in [('Engine report',engine),('Sensor report',sensor),('Fleet report',fleet),('Maintenance report',maintenance),('Benchmark report',benchmark),('Rename without data change',rename),('List saved snapshots',listing)]:run(name,fn)
        finally:
            run('Delete smoke records only',cleanup)
    out=Path('reports/FD001/api/report_smoke.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(results,indent=2),encoding='utf-8');print(f'{sum(x["passed"] for x in results)}/{len(results)} passed: {out}')
    return 0 if all(x['passed'] for x in results) else 1

if __name__=='__main__':raise SystemExit(main())
