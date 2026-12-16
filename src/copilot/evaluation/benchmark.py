import argparse
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from src.copilot.llm_client import ask, MODELS
from .question_bank import build
from .metrics import score

def main():
    p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS)); p.add_argument('--limit',type=int,default=60); p.add_argument('--output',type=Path,default=Path('reports/FD001/copilot/llm_benchmark')); args=p.parse_args()
    if not 1<=args.limit<=60: p.error('limit must be 1..60')
    cases=build(); cases=[cases[i+j*10] for i in range(10) for j in range(6)][:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    for model in args.models:
        rows=[]; path=args.output/(model.replace(':','_')+'.jsonl')
        with path.open('w',encoding='utf-8') as f:
            for case in cases:
                try:
                    result=ask(model,case['evidence'],case['question']); valid,correct=score(result['text'],case['expected']); row={**case,**result,'valid':valid,'correct':correct,'error':None}
                except Exception as exc:
                    row={**case,'valid':False,'correct':False,'error':str(exc)}
                rows.append(row); f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush(); print(model,case['id'],row['correct'],row['error'],flush=True)
        groups=defaultdict(list)
        for r in rows: groups[r['category']].append(r)
        summary={'model':model,'n':len(rows),'accuracy':mean(r['correct'] for r in rows),'json_validity':mean(r['valid'] for r in rows),'errors':sum(r['error'] is not None for r in rows),'category_accuracy':{k:mean(r['correct'] for r in v) for k,v in groups.items()},'mean_seconds':mean([r['seconds'] for r in rows if 'seconds' in r]) if any('seconds' in r for r in rows) else None}
        (args.output/(model.replace(':','_')+'_summary.json')).write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(summary)
if __name__=='__main__': main()
