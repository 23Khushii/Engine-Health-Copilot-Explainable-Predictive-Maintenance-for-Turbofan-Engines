"""Per-browser chat state. Never retry a possibly executed POST automatically."""
from dataclasses import dataclass, field
import json
import math
from uuid import UUID
from .client import DashboardError, ChatRequestError

STATUSES = {'ok','clarify','blocked','unknown','evidence_only','unverified_narrative','generation_failed'}
INTENTS = {'engine','compare','history','ranking','fleet','explain','knowledge','clarify','greeting'}
MAX_TURNS = 50


def require(ok, message):
    if not ok:
        raise DashboardError('Invalid chat response: ' + message)


def uuid_string(value):
    require(isinstance(value,str),'missing session ID')
    try:
        return str(UUID(value))
    except (ValueError,AttributeError) as exc:
        raise DashboardError('Invalid chat response: malformed session ID') from exc


def finite_json(value):
    try:
        json.dumps(value,allow_nan=False)
    except (ValueError,TypeError) as exc:
        raise DashboardError('Invalid chat response: non-JSON or nonfinite value') from exc


def numeric(value):
    return type(value) in (int,float) and math.isfinite(value)


def engine_row(row):
    require(isinstance(row,dict),'missing engine facts')
    require(all(type(row.get(k)) is int and row[k]>0 for k in ('engine_id','cycle')), 'invalid engine or cycle')
    keys=('Ensemble_RUL','RUL_Lower','RUL_Upper','Health_Index','Risk_10','Risk_25','Risk_50')
    require(all(numeric(row.get(k)) for k in keys),'invalid engine values')
    require(0<=row['RUL_Lower']<=row['Ensemble_RUL']<=row['RUL_Upper'],'invalid interval')
    require(all(0<=row[k]<=100 for k in keys[3:]),'invalid health or risk score')
    require(row.get('Health_Status') in ('Critical','Poor','Fair','Good','Healthy'),'invalid health status')
    require(type(row.get('Persistent_Alert')) is bool,'invalid anomaly flag')


def parse_reply(payload, expected_id=None):
    require(isinstance(payload,dict),'expected object')
    sid=uuid_string(payload.get('session_id'))
    require(expected_id is None or sid==expected_id,'session mismatch')
    r=payload.get('response')
    require(isinstance(r,dict),'missing response')
    finite_json(r)
    require(isinstance(r.get('status'),str) and r['status'] in STATUSES,'invalid status')
    require(isinstance(r.get('intent'),str) and r['intent'] in INTENTS,'invalid intent')
    require(all(isinstance(r.get(k),str) and r[k].strip() for k in ('narrative','limitation')),'missing narrative or limitation')
    f=r.get('facts'); sources=r.get('sources')
    require(isinstance(f,dict) and isinstance(sources,list),'missing facts or sources')
    for s in sources:
        require(isinstance(s,dict) and all(isinstance(s.get(k),str) and s[k] for k in ('id','source','text')),'invalid source')
        require(type(s.get('start_line')) is int and type(s.get('end_line')) is int and 1<=s['start_line']<=s['end_line'],'invalid source lines')
    if r['status']=='evidence_only':
        require(bool(sources),'missing retrieved evidence')
    if r['status']!='ok':
        return sid,r
    intent=r['intent']
    if intent in ('engine','compare'):
        rows=f.get('engines');require(isinstance(rows,list) and len(rows)==(1 if intent=='engine' else 2),'invalid engine count')
        for row in rows: engine_row(row)
        require(len({row['engine_id'] for row in rows})==len(rows),'duplicate engine')
    elif intent=='explain':
        engine_row(f.get('engine'));m=f.get('top_xgb_shap')
        require(isinstance(m,dict) and 0<len(m)<=5 and all(isinstance(k,str) and numeric(v) for k,v in m.items()),'invalid SHAP facts')
        require(isinstance(f.get('attribution_limitation'),str) and isinstance(f.get('hybrid'),dict),'missing attribution context')
    elif intent=='history':
        for k in ('first','latest'): engine_row(f.get(k))
        require(f['first']['engine_id']==f['latest']['engine_id'] and type(f.get('observations')) is int and f['observations']==f['latest']['cycle'] and f['first']['cycle']==1,'invalid history summary')
    elif intent=='ranking':
        rows=f.get('engines');requested=f.get('requested');returned=f.get('returned')
        require(isinstance(rows,list) and type(requested) is int and type(returned) is int and 0<=returned==len(rows)<=requested<=20,'invalid ranking count')
        for rank,row in enumerate(rows,1):
            require(isinstance(row,dict) and type(row.get('engine_id')) is int and row['engine_id']>0 and type(row.get('Fleet_Rank')) is int and row['Fleet_Rank']==rank,'invalid rank')
            require(numeric(row.get('Ensemble_RUL')) and numeric(row.get('RUL_Lower')) and 0<=row['RUL_Lower']<=row['Ensemble_RUL'],'invalid ranking RUL')
            require(row.get('Maintenance_Priority') in ('Immediate','Urgent','Scheduled','Monitor','Routine'),'invalid priority')
        require(len({row['engine_id'] for row in rows})==len(rows),'duplicate ranked engine')
    elif intent=='fleet':
        require(type(f.get('engines')) is int and f['engines']>0,'invalid fleet count')
        require(numeric(f.get('mean_rul')) and f['mean_rul']>=0 and numeric(f.get('mean_health')) and 0<=f['mean_health']<=100,'invalid fleet metrics')
        require(all(type(f.get(k)) is int and 0<=f[k]<=f['engines'] for k in ('persistent_alerts','immediate_or_urgent')),'invalid fleet alerts')
    elif intent=='greeting':
        require(not f and not sources,'greeting must not contain model facts or evidence')
    else:
        require(False,'unexpected successful intent')
    return sid,r


@dataclass
class Conversation:
    origin: str
    session_id: str | None = None
    turns: list = field(default_factory=list)
    needs_reset: bool = False

    def _check_origin(self,client):
        if self.origin!=client.base_url:
            raise DashboardError('Backend changed. Start a new chat before sending questions.')

    def send(self,client,question):
        self._check_origin(client)
        if self.needs_reset:
            raise DashboardError('Start a new chat or reset the session before continuing.')
        if not isinstance(question,str) or not 1<=len(question.strip())<=1000:
            raise DashboardError('Enter a question of 1–1000 characters.')
        question=question.strip()
        try:
            sid,response=parse_reply(client.chat(question,self.session_id),self.session_id)
        except DashboardError:
            # POST could have reached the server even if transport or validation fails.
            self.needs_reset=True
            raise
        self.session_id=sid
        self.turns.append({'question':question,'response':response})
        self.turns=self.turns[-MAX_TURNS:]
        return response

    def reset(self,client):
        self._check_origin(client)
        if self.session_id is not None:
            try:
                payload=client.reset_chat(self.session_id)
                require(payload.get('status')=='reset' and uuid_string(payload.get('session_id'))==self.session_id,'reset acknowledgment mismatch')
            except ChatRequestError as exc:
                if exc.status_code!=404:
                    self.needs_reset=True
                    raise
                self.session_id=None # Already gone on server.
            except DashboardError:
                self.needs_reset=True
                raise
        self.turns.clear();self.needs_reset=False

    def export(self):
        # Session ID is a bearer-like handle. Never include it in downloads.
        return json.dumps({'dataset':'FD001','research_only':True,'turns':self.turns},ensure_ascii=False,indent=2,allow_nan=False)
