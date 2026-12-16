const numbers = ['XGBoost_RUL','LSTM_RUL','Ensemble_RUL','Model_Disagreement','Target_Coverage','RUL_Lower','RUL_Upper','Interval_Width','Anomaly_Score','Anomaly_Threshold','RUL_Health','Anomaly_Health','Conservative_Health','Health_Index','Risk_10','Risk_25','Risk_50'] as const;
const labels = ['Health_Status','Health_Configuration','Risk_Method','Risk_Category_10','Risk_Category_25','Risk_Category_50'] as const;
const flags = ['Is_Anomalous','Persistent_Alert'] as const;
export type Assessment = Record<typeof numbers[number],number> & Record<typeof labels[number],string> & Record<typeof flags[number],boolean> & {engine_id:number;cycle:number};
export type Snapshot = {latest:Assessment;history:Assessment[]};
export type Explanation = {feature_shap:Record<string,number>;sensor_shap:Record<string,number>;hybrid:Record<string,number>;limitation:string};
function require(ok:unknown,message:string):asserts ok {if(!ok)throw Error('Invalid engine response: '+message);}
function obj(x:unknown):Record<string,unknown>{require(x!==null&&typeof x==='object'&&!Array.isArray(x),'object expected');return x as Record<string,unknown>}
function num(x:unknown):number{require(typeof x==='number'&&Number.isFinite(x),'nonfinite or missing number');return x}
const close=(a:number,b:number,t=.001)=>Math.abs(a-b)<=t;
const band=(n:number,states:string[])=>states[Math.min(4,Math.floor(n/20))];
export function parseAssessment(raw:unknown,id:number):Assessment{
 const r=obj(raw);require(Number.isInteger(id)&&id>0&&r.engine_id===id,'engine ID');require(typeof r.cycle==='number'&&Number.isInteger(r.cycle)&&r.cycle>0,'cycle');
 for(const k of numbers)num(r[k]);for(const k of labels)require(typeof r[k]==='string','label');for(const k of flags)require(typeof r[k]==='boolean','flag');
 const a=Object.fromEntries(['engine_id','cycle',...numbers,...labels,...flags].map(k=>[k,r[k]])) as Assessment;
 require(a.Health_Configuration==='H6'&&a.Risk_Method==='R2'&&close(a.Target_Coverage,.9,1e-9),'configuration');
 require([a.XGBoost_RUL,a.LSTM_RUL,a.Ensemble_RUL].every(n=>n>=0&&n<=175.000001)&&a.RUL_Lower>=0&&a.RUL_Lower<=a.Ensemble_RUL&&a.Ensemble_RUL<=a.RUL_Upper,'RUL bounds');
 require(close(a.Ensemble_RUL,.55*a.XGBoost_RUL+.45*a.LSTM_RUL)&&close(a.Model_Disagreement,Math.abs(a.XGBoost_RUL-a.LSTM_RUL))&&close(a.Interval_Width,a.RUL_Upper-a.RUL_Lower),'RUL reconciliation');
 require(a.Anomaly_Score>=0&&a.Anomaly_Score<=1&&a.Anomaly_Threshold>0&&a.Anomaly_Threshold<1&&a.Is_Anomalous===(a.Anomaly_Score>a.Anomaly_Threshold)&&(!a.Persistent_Alert||a.Is_Anomalous),'anomaly flags');
 require([a.Health_Index,a.RUL_Health,a.Anomaly_Health,a.Conservative_Health].every(n=>n>=0&&n<=100)&&a.Health_Status===band(a.Health_Index,['Critical','Poor','Fair','Good','Healthy']),'health band');
 require(a.Risk_10<=a.Risk_25+1e-10&&a.Risk_25<=a.Risk_50+1e-10,'risk ordering');
 for(const h of [10,25,50] as const){const n=a[`Risk_${h}`];require(n>=0&&n<=100&&a[`Risk_Category_${h}`]===band(n,['Minimal','Low','Moderate','High','Critical']),'risk band')}
 return a;
}
function match(a:Assessment,b:Assessment){require(a.engine_id===b.engine_id&&a.cycle===b.cycle&&numbers.every(k=>close(a[k],b[k]))&&[...labels,...flags].every(k=>a[k]===b[k]),'assessment mismatch')}
export function parseSnapshot(latest:unknown,history:unknown,id:number):Snapshot{const a=parseAssessment(latest,id),h=obj(history);require(h.engine_id===id&&Array.isArray(h.history)&&h.history.length>0&&h.observations===h.history.length,'history count');const rows=h.history.map((x,i)=>{const r=parseAssessment(x,id);require(r.cycle===i+1,'noncontiguous history');return r});match(a,rows[rows.length-1]);return {latest:a,history:rows}}
const map=(x:unknown)=>{const o=obj(x);require(Object.keys(o).length>0,'empty attribution');return Object.fromEntries(Object.entries(o).map(([k,v])=>[k,num(v)]))};
const sum=(x:Record<string,number>)=>Object.values(x).reduce((a,b)=>a+b,0);
export function parseExplanation(raw:unknown,a:Assessment):Explanation{const r=obj(raw);match(a,parseAssessment(r.assessment,a.engine_id));const x=map(r.xgboost),h=map(r.hybrid),f=map(r.feature_shap),w=map(r.weighted_feature_shap),v=map(r.feature_values),s=map(r.sensor_shap);require([x,h].every(o=>o.engine_id===a.engine_id&&o.cycle===a.cycle),'explanation identity');require(Object.keys(f).length===Object.keys(w).length&&Object.keys(f).length===Object.keys(v).length&&Object.keys(f).every(k=>close(w[k],.55*f[k],1e-7)&&Number.isFinite(v[k])),'weighted attribution');const g:Record<string,number>={};for(const [k,val] of Object.entries(f)){const m=/^sensor_(\d+)(?:_|$)/.exec(k),key=m?'sensor_'+m[1]:k;g[key]=(g[key]??0)+val}require(Object.keys(g).length===Object.keys(s).length&&Object.keys(g).every(k=>close(g[k],s[k],1e-7)),'sensor aggregation');require(close(x.Base_RUL+sum(f),x.Raw_RUL)&&close(x.Reconstructed_RUL,x.Raw_RUL)&&close(x.Raw_RUL+x.Clipping_Adjustment,x.Predicted_RUL)&&close(x.Predicted_RUL,a.XGBoost_RUL),'raw SHAP reconciliation');require(close(h.Weighted_XGB_Baseline,.55*x.Base_RUL)&&close(h.Weighted_XGB_Clipping,.55*x.Clipping_Adjustment)&&close(h.Weighted_LSTM_Output,.45*a.LSTM_RUL)&&close(h.Weighted_XGB_Baseline+sum(w)+h.Weighted_XGB_Clipping+h.Weighted_LSTM_Output,h.Reconstructed_Hybrid)&&close(h.Reconstructed_Hybrid,h.Hybrid_RUL)&&close(h.Hybrid_RUL,a.Ensemble_RUL),'hybrid reconciliation');require(typeof r.limitation==='string'&&r.limitation.trim(),'missing limitation');return {feature_shap:f,sensor_shap:s,hybrid:h,limitation:r.limitation}}
export const topAttributions=(m:Record<string,number>,n=12)=>Object.entries(m).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])||a[0].localeCompare(b[0])).slice(0,n);
export function historyCsv(rows:Assessment[]){const keys=['engine_id','cycle',...numbers,...flags,...labels] as const;return [keys.join(','),...rows.map(a=>keys.map(k=>String(a[k])).join(','))].join('\r\n')}
