export const priorities = ['Immediate','Urgent','Scheduled','Monitor','Routine'] as const;
export type Priority = typeof priorities[number];
export interface Engine {
 engine_id:number; cycle:number; Fleet_Rank:number; Ensemble_RUL:number; RUL_Lower:number; RUL_Upper:number;
 Health_Index:number; Health_Status:string; Persistent_Alert:boolean; Maintenance_Priority:Priority; Selected_For_Review:boolean;
 Risk_10:number; Risk_25:number; Risk_50:number;
}
export interface Fleet { engines:Engine[]; summary:{engines:number;mean_rul:number;mean_health:number;priority_counts:Record<Priority,number>;persistent_alerts:number;immediate_or_urgent:number;review_capacity:number;urgent_not_selected:number}; }
function object(x:unknown):Record<string,unknown>{if(!x||typeof x!=='object'||Array.isArray(x))throw Error('Invalid response object');return x as Record<string,unknown>}
function num(x:unknown, min=0,max=Infinity):number{if(typeof x!=='number'||!Number.isFinite(x)||x<min||x>max)throw Error('Invalid numeric value in fleet response');return x}
function integer(x:unknown,min=0,max=Infinity){const n=num(x,min,max);if(!Number.isInteger(n))throw Error('Invalid integer in fleet response');return n}
function bool(x:unknown):boolean{if(typeof x!=='boolean')throw Error('Invalid fleet flag');return x}
export function parseFleet(raw:unknown,capacity:number):Fleet {
 integer(capacity,0,100);const root=object(raw),s=object(root.summary),counts=object(s.priority_counts);
 if(!Array.isArray(root.engines)||!root.engines.length)throw Error('Fleet has no observations');
 const engines=root.engines.map((v:unknown):Engine=>{const e=object(v),p=e.Maintenance_Priority,h=e.Health_Status;
 if(!priorities.includes(p as Priority)||typeof h!=='string'||!['Critical','Poor','Fair','Good','Healthy'].includes(h))throw Error('Invalid condition category');
 const rul=num(e.Ensemble_RUL),lower=num(e.RUL_Lower),upper=num(e.RUL_Upper),r10=num(e.Risk_10,0,100),r25=num(e.Risk_25,0,100),r50=num(e.Risk_50,0,100);
 if(lower>rul||rul>upper||r10>r25+1e-8||r25>r50+1e-8)throw Error('Inconsistent interval or risk scores');
 return {engine_id:integer(e.engine_id,1),cycle:integer(e.cycle,1),Fleet_Rank:integer(e.Fleet_Rank,1),Ensemble_RUL:rul,RUL_Lower:lower,RUL_Upper:upper,Health_Index:num(e.Health_Index,0,100),Health_Status:h,Persistent_Alert:bool(e.Persistent_Alert),Maintenance_Priority:p as Priority,Selected_For_Review:bool(e.Selected_For_Review),Risk_10:r10,Risk_25:r25,Risk_50:r50};
 }).sort((a,b)=>a.Fleet_Rank-b.Fleet_Rank);
 const n=engines.length,urgent=(e:Engine)=>e.Maintenance_Priority==='Immediate'||e.Maintenance_Priority==='Urgent';
 if(capacity>n||new Set(engines.map(e=>e.engine_id)).size!==n||engines.some((e,i)=>e.Fleet_Rank!==i+1||e.Selected_For_Review!==(i<capacity)))throw Error('Inconsistent fleet rank or review allocation');
 const priority_counts=Object.fromEntries(priorities.map(p=>[p,integer(counts[p],0,n)])) as Record<Priority,number>;
 const summary={engines:integer(s.engines,1),mean_rul:num(s.mean_rul),mean_health:num(s.mean_health,0,100),priority_counts,persistent_alerts:integer(s.persistent_alerts,0,n),immediate_or_urgent:integer(s.immediate_or_urgent,0,n),review_capacity:integer(s.review_capacity,0,n),urgent_not_selected:integer(s.urgent_not_selected,0,n)};
 if(summary.engines!==n||summary.review_capacity!==capacity||priorities.some(p=>priority_counts[p]!==engines.filter(e=>e.Maintenance_Priority===p).length)||summary.persistent_alerts!==engines.filter(e=>e.Persistent_Alert).length||summary.immediate_or_urgent!==engines.filter(urgent).length||summary.urgent_not_selected!==engines.filter(e=>urgent(e)&&!e.Selected_For_Review).length||Math.abs(summary.mean_rul-engines.reduce((a,e)=>a+e.Ensemble_RUL,0)/n)>1e-6||Math.abs(summary.mean_health-engines.reduce((a,e)=>a+e.Health_Index,0)/n)>1e-6)throw Error('Fleet summary does not match engine records');
 return {engines,summary};
}
export const asset=(id:number)=>`TF-${String(id).padStart(3,'0')}`;
export function filterFleet(engines:Engine[],query:string,priority:string,alerts:boolean,selected:boolean){const q=query.trim().toLowerCase();return engines.filter(e=>(!q||asset(e.engine_id).toLowerCase().includes(q)||String(e.engine_id)===q)&&(priority==='All'||e.Maintenance_Priority===priority)&&(!alerts||e.Persistent_Alert)&&(!selected||e.Selected_For_Review));}
export function csv(engines:Engine[]):string{const cols=['engine_id','Fleet_Rank','cycle','Ensemble_RUL','RUL_Lower','RUL_Upper','Health_Index','Health_Status','Maintenance_Priority','Persistent_Alert','Selected_For_Review'] as const;return [cols.join(','),...engines.map(e=>cols.map(k=>String(e[k])).join(','))].join('\r\n');}
