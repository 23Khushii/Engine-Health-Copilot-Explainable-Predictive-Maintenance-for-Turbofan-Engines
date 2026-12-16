export type Source={id:string;source:string;start_line:number;end_line:number;text:string};
export type Reply={intent:string;facts:Record<string,unknown>;sources:Source[];narrative:string;status:string;limitation:string};
export type Turn={question:string;response:Reply};
export const statuses=['ok','clarify','blocked','unknown','evidence_only','unverified_narrative','generation_failed'];
function object(x:unknown):Record<string,unknown>{if(!x||typeof x!=='object'||Array.isArray(x))throw Error('Invalid response object');return x as Record<string,unknown>}
function text(x:unknown):string{if(typeof x!=='string'||!x.trim())throw Error('Invalid response text');return x}
function integer(x:unknown):number{if(typeof x!=='number'||!Number.isSafeInteger(x)||x<1)throw Error('Invalid positive integer');return x}
function finite(x:unknown,min=0,max=Infinity):number{if(typeof x!=='number'||!Number.isFinite(x)||x<min||x>max)throw Error('Invalid numeric fact');return x}
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
export function parseChat(input:unknown,expectedSession:string|null):{session_id:string;response:Reply}{
 const envelope=object(input),session_id=text(envelope.session_id);if(!uuid.test(session_id)||(expectedSession!==null&&session_id!==expectedSession))throw Error('Invalid chat session');
 const r=object(envelope.response),intent=text(r.intent),status=text(r.status),facts=object(r.facts),narrative=text(r.narrative),limitation=text(r.limitation);
 if(!statuses.includes(status)||!Array.isArray(r.sources))throw Error('Invalid response status or sources');
 const sources=r.sources.map(v=>{const s=object(v),start_line=integer(s.start_line),end_line=integer(s.end_line);if(end_line<start_line)throw Error('Invalid source lines');return {id:text(s.id),source:text(s.source),start_line,end_line,text:text(s.text)}});
 if(status==='evidence_only'&&!sources.length)throw Error('Evidence missing');
 if(status==='evidence_only')for(const m of narrative.matchAll(/\[(\d+)\]/g)){if(Number(m[1])<1||Number(m[1])>sources.length)throw Error('Invalid citation')}
 if(status==='ok'){
  if(intent==='engine'||intent==='compare'){if(!Array.isArray(facts.engines)||facts.engines.length!==(intent==='engine'?1:2))throw Error('Invalid engine list');facts.engines.forEach(checkEngine)}
  if(intent==='explain'){checkEngine(facts.engine);const shap=object(facts.top_xgb_shap);for(const x of Object.values(shap))finite(x,-Infinity);text(facts.attribution_limitation)}
  if(intent==='history'){const n=integer(facts.observations),a=checkEngine(facts.first),b=checkEngine(facts.latest);if(a.engine_id!==b.engine_id||a.cycle!==1||b.cycle!==n)throw Error('History mismatch')}
  if(intent==='ranking'){const n=integer(facts.requested),k=integer(facts.returned);if(!Array.isArray(facts.engines)||facts.engines.length!==k||k>n)throw Error('Invalid ranking');facts.engines.forEach((v,i)=>{const e=object(v);integer(e.engine_id);if(e.Fleet_Rank!==i+1)throw Error('Invalid rank');finite(e.Ensemble_RUL);finite(e.RUL_Lower);text(e.Maintenance_Priority)})}
  if(intent==='fleet'){integer(facts.engines);finite(facts.mean_rul);finite(facts.mean_health,0,100);finite(facts.persistent_alerts);finite(facts.immediate_or_urgent)}
 }
 return {session_id,response:{intent,facts,sources,narrative,status,limitation}};
}
function checkEngine(v:unknown){const e=object(v),engine_id=integer(e.engine_id),cycle=integer(e.cycle),rul=finite(e.Ensemble_RUL),lo=finite(e.RUL_Lower),hi=finite(e.RUL_Upper);if(lo>rul||hi<rul)throw Error('Invalid interval');finite(e.Health_Index,0,100);text(e.Health_Status);if(typeof e.Persistent_Alert!=='boolean')throw Error('Invalid anomaly flag');const a=finite(e.Risk_10,0,100),b=finite(e.Risk_25,0,100),c=finite(e.Risk_50,0,100);if(a>b+1e-7||b>c+1e-7)throw Error('Invalid risk order');return {engine_id,cycle}}
export function appendTurn(turns:Turn[],turn:Turn){return [...turns,turn].slice(-50)}
export function exportConversation(turns:Turn[]){return JSON.stringify({dataset:'FD001',research_only:true,turns},null,2)}
