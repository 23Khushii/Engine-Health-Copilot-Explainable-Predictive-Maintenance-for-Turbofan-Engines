"""Verify a running local API against previously recorded FD001 results."""
import argparse
import math
import time
from pathlib import Path
import json
import httpx


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    results = []
    with httpx.Client(base_url=f'http://127.0.0.1:{args.port}', timeout=300) as client:
        def check(name, method, url, validate, **kwargs):
            start = time.perf_counter()
            try:
                r = client.request(method, url, **kwargs)
                r.raise_for_status()
                body = r.json()
                if not validate(body):
                    raise AssertionError('Unexpected response values')
                results.append({'name': name, 'passed': True, 'seconds': time.perf_counter()-start})
                print(name, 'PASS', flush=True)
                return body
            except Exception as e:
                results.append({'name':name,'passed':False,'seconds':time.perf_counter()-start,'error':str(e)})
                print(name, 'FAIL', str(e), flush=True)
                return None
        check('liveness','GET','/health',lambda b:b['status']=='ok')
        check('model configuration','GET','/api/v1/models',lambda b:b['dataset']=='FD001' and b['risk']=='R2' and b['ranking']=='P1')
        check('fleet','GET','/api/v1/fleet?capacity=20',lambda b:len(b['engines'])==100 and b['summary']['review_capacity']==20 and sum(e['Selected_For_Review'] for e in b['engines'])==20)
        check('fleet summary','GET','/api/v1/fleet/summary',lambda b:b['engines']==100 and b['persistent_alerts']==28 and b['immediate_or_urgent']==15 and math.isclose(b['mean_rul'],83.026225,abs_tol=.001))
        check('priorities','GET','/api/v1/fleet/priorities?capacity=5',lambda b:[e['engine_id'] for e in b['engines']]==[81,34,76,82,35])
        check('engine assessment','GET','/api/v1/engines/81',lambda b:b['engine_id']==81 and b['cycle']==213 and b['Health_Status']=='Critical' and math.isclose(b['Ensemble_RUL'],3.9991205,abs_tol=.001))
        check('engine history','GET','/api/v1/engines/81/history',lambda b:b['observations']==213 and b['history'][0]['cycle']==1 and b['history'][-1]['cycle']==213)
        check('SHAP explanation','GET','/api/v1/engines/81/explain',lambda b:math.isclose(b['hybrid']['Hybrid_RUL'],b['hybrid']['Reconstructed_Hybrid'],abs_tol=.001) and 'sensor_4_rolling_mean' in b['feature_shap'])
        chat=check('chat','POST','/api/v1/copilot/chat',lambda b:b['response']['status']=='ok' and b['response']['facts']['engines'][0]['engine_id']==81,json={'question':'Assess engine 81'})
        if chat:
            sid=chat['session_id']
            check('follow-up','POST','/api/v1/copilot/chat',lambda b:b['response']['facts']['engines'][0]['engine_id']==81,json={'question':'What is its RUL?','session_id':sid})
            check('reset','POST','/api/v1/copilot/reset',lambda b:b['status']=='reset',json={'session_id':sid})
            check('reset clarification','POST','/api/v1/copilot/chat',lambda b:b['response']['status']=='clarify',json={'question':'What is its RUL?','session_id':sid})
        else:
            for name in ('follow-up','reset','reset clarification'):
                results.append({'name':name,'passed':False,'seconds':0,'error':'Skipped: chat failed'})
        check('knowledge retrieval','POST','/api/v1/copilot/chat',lambda b:b['response']['status']=='evidence_only' and 'not calibrated failure probabilities' in b['response']['narrative'],json={'question':'Are failure risk scores actual probabilities?'})
    passed=sum(r['passed'] for r in results)
    path=Path('reports/FD001/api/smoke.json'); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'passed':passed,'total':len(results),'scenarios':results},indent=2,allow_nan=False),encoding='utf-8')
    print(f'{passed}/{len(results)} passed: {path}')
    return 0 if passed==len(results) else 1


if __name__=='__main__':
    raise SystemExit(main())
