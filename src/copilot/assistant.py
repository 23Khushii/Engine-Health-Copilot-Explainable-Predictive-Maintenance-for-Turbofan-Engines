"""Research-only copilot: deterministic facts, optional grounded narrative."""
import re
import json
from .llm_client import ask

LIMITATION = 'Research prototype, not certified maintenance guidance. Risk scores are heuristic, not probabilities; intervals have no formal coverage guarantee.'

def route(question):
    if not isinstance(question,str) or not question.strip() or len(question)>1000:
        raise ValueError('Expected a question of 1–1000 characters')
    q=question.lower()
    ids=list(dict.fromkeys(int(x) for x in re.findall(r'\bengines?\s*#?\s*(\d+)',q)))
    if ids and 'compare' in q:
        ids=list(dict.fromkeys(ids+[int(x) for x in re.findall(r'\b(?:and|vs\.?|versus)\s*#?\s*(\d+)\b',q)]))
    if len(ids)>2: raise ValueError('At most two engines per question')
    if ids:
        return ('compare' if len(ids)==2 else 'history' if re.search(r'\b(history|trend|over time|degraded)\b',q) else 'explain' if re.search(r'\b(why|explain|shap)\b',q) else 'engine',ids,0)
    if re.search(r'\b(top|first|prioriti[sz]e|review)\b',q) and not re.search(r'\b(how|method|formula)\b',q):
        m=re.search(r'\b(?:top|first)\s+(\d+)\b|\b(\d+)\s+engines\b',q)
        words={'one':1,'two':2,'three':3,'four':4,'five':5,'ten':10}
        w=re.search(r'\b('+'|'.join(words)+r')\b',q)
        k=int(m.group(1) or m.group(2)) if m else words[w.group(1)] if w else 5
        if not 1<=k<=20: raise ValueError('Review count must be 1–20')
        return 'ranking',[],k
    if 'fleet' in q and not re.search(r'\b(how|method|formula)\b',q): return 'fleet',[],0
    if re.search(r'\b(engine|engines)\b',q) and re.search(r'\b(what is the|show|assess)\b',q) and not re.search(r'\b(index|formula|method)\b',q): return 'clarify',[],0
    return 'knowledge',[],0

FIELDS=('engine_id','cycle','Ensemble_RUL','RUL_Lower','RUL_Upper','Health_Index','Health_Status','Persistent_Alert','Risk_10','Risk_25','Risk_50')
def compact(row): return {k:row[k] for k in FIELDS}

class Copilot:
    def __init__(self, history, intelligence, retriever, llm=ask, model='qwen3:8b'):
        self.history=history.copy(deep=True); self.intelligence=intelligence; self.retriever=retriever; self.llm=llm; self.model=model
    def answer(self, question):
        intent,ids,k=route(question)
        out={'intent':intent,'facts':{},'sources':[],'narrative':None,'status':'ok','limitation':LIMITATION}
        if intent=='clarify' or any(i not in set(self.history.engine_id) for i in ids):
            out.update(status='clarify',narrative='Please specify an engine ID present in the supplied dataset.'); return out
        if intent in ('engine','compare'):
            out['facts']={'engines':[compact(self.intelligence.assess_engine(self.history,i)) for i in ids]}
        elif intent=='explain':
            e=self.intelligence.explain_engine(self.history,ids[0]); s=e['feature_shap']; top=sorted(((k,v) for k,v in s.items() if k not in ('engine_id','cycle')),key=lambda x:abs(x[1]),reverse=True)[:5]
            out['facts']={'engine':compact(e['assessment']),'top_xgb_shap':dict(top),'hybrid':e['hybrid'],'attribution_limitation':e['limitation']}
        elif intent=='history':
            h=self.intelligence.get_engine_history(self.history,ids[0]); out['facts']={'observations':len(h),'first':compact(h.iloc[0].to_dict()),'latest':compact(h.iloc[-1].to_dict())}
        elif intent in ('fleet','ranking'):
            f=self.intelligence.assess_fleet(self.history,capacity=min(k,len(set(self.history.engine_id))) if k else None)
            if intent=='fleet': out['facts']=self.intelligence.get_fleet_summary(f)
            else: out['facts']={'requested':k,'returned':min(k,len(f)),'engines':f.head(k)[['engine_id','Fleet_Rank','Ensemble_RUL','RUL_Lower','Maintenance_Priority']].to_dict('records')}
        # Numeric results bypass generation entirely; no model can alter these facts.
        if intent!='knowledge':
            out['narrative']='Computed from the supplied observed FD001 history. See verified facts.'; json.dumps(out,allow_nan=False); return out
        hits=self.retriever.search(question,k=3)
        out['sources']=[{k:h[k] for k in ('id','source','start_line','end_line','text')} for h in hits]
        if not hits: out.update(status='unknown',narrative='No retrieved evidence.'); return out
        try:
            raw=self.llm(self.model,out['sources'],question)
            value=json.loads(raw['text'])['answer']
            if not isinstance(value,str) or not value.strip(): raise ValueError('Expected narrative string')
            out.update(narrative=value,status='unverified_narrative')
        except (ValueError,KeyError,TypeError,OSError): out.update(status='generation_failed',narrative='Generation failed; inspect retrieved evidence.')
        return out
