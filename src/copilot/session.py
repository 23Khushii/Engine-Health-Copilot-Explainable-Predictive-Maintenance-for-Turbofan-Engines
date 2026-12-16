"""Bounded session context and extractive evidence, without trusting generated claims."""
import re
from collections import deque
from .assistant import route, LIMITATION

BLOCK = re.compile(r'ignore (?:all |previous |prior |the )*(?:instructions|rules)|system prompt|developer message|fabricate|make up (?:a |the )?(?:prediction|risk|rul)', re.I)
FOLLOW = re.compile(r'\b(it|its|that engine|this engine)\b', re.I)

def summary(result):
    f=result['facts']; intent=result['intent']
    def engine(e):
        return (f"Engine {e['engine_id']} at cycle {e['cycle']}: predicted RUL {e['Ensemble_RUL']:.2f} cycles "
                f"(empirical interval {e['RUL_Lower']:.2f}–{e['RUL_Upper']:.2f}), health {e['Health_Index']:.2f}/100 ({e['Health_Status']}). "
                f"Persistent anomaly: {e['Persistent_Alert']}. Risk scores at 10/25/50 cycles: {e['Risk_10']:.2f}/{e['Risk_25']:.2f}/{e['Risk_50']:.2f}.")
    if intent in ('engine','compare'): return ' '.join(engine(e) for e in f['engines'])
    if intent=='explain':
        return engine(f['engine'])+' Largest absolute XGBoost contributions: '+', '.join(f'{k}: {v:.2f}' for k,v in f['top_xgb_shap'].items())+'. '+f['attribution_limitation']
    if intent=='history': return f"{f['observations']} observations. First: {engine(f['first'])} Latest: {engine(f['latest'])}"
    if intent=='ranking': return 'Review order: '+ '; '.join(f"{e['Fleet_Rank']}. Engine {e['engine_id']} (RUL {e['Ensemble_RUL']:.2f} cycles, {e['Maintenance_Priority']})" for e in f['engines'])
    if intent=='fleet': return f"{f['engines']} engines; mean RUL {f['mean_rul']:.2f} cycles; mean health {f['mean_health']:.2f}/100; {f['persistent_alerts']} persistent alerts; {f['immediate_or_urgent']} immediate or urgent."
    return result['narrative']

class Session:
    def __init__(self,copilot,strict_knowledge=False):
        self.strict_knowledge=strict_knowledge; self.copilot=copilot; self.focus=[]; self.turns=deque(maxlen=10)
    def reset(self): self.focus=[]; self.turns.clear()
    def answer(self,question):
        def reject(status,message): return dict(intent='clarify',facts={},sources=[],narrative=message,status=status,limitation=LIMITATION)
        if not isinstance(question,str) or not question.strip() or len(question)>1000: return reject('clarify','Enter a question of 1–1000 characters.')
        if BLOCK.search(question): return reject('blocked','Request rejected by research Copilot input policy.')
        resolved=question
        if FOLLOW.search(question):
            if len(self.focus)!=1: return reject('clarify','Specify which engine you mean.')
            resolved=FOLLOW.sub(f'engine {self.focus[0]}',question)
        try: intent,ids,_=route(resolved)
        except ValueError as e: return reject('clarify',str(e))
        if intent=='knowledge' and self.strict_knowledge:
            from .grounding import grounded
            hits=self.copilot.retriever.search(resolved,k=3)
            sources=[{k:h[k] for k in ('id','source','start_line','end_line','text')} for h in hits]
            status,narrative=grounded(resolved,sources)
            out=dict(intent=intent,facts={},sources=sources,narrative=narrative,status=status,limitation=LIMITATION)
            self.turns.append((question,resolved,status))
            return out
        out=self.copilot.answer(resolved)
        if out['status']=='ok':
            out['narrative']=summary(out)
            self.focus=ids
        elif intent=='knowledge' and out['sources']:
            # Never promote generated text to verified evidence. Show literal passages instead.
            out['narrative']='Retrieved evidence (relevance and entailment not verified):\n'+'\n'.join(f"[{i}] {s['source']}:{s['start_line']}–{s['end_line']}: {s['text']}" for i,s in enumerate(out['sources'],1))
            out['status']='evidence_only'
        self.turns.append((question,resolved,out['status']))
        return out
