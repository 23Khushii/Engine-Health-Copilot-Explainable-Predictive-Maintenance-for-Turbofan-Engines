export const models=['XGBoost','LSTM','Hybrid_Ensemble'] as const;
export const scopes=['Overall','RUL<=25','RUL<=50'] as const;
export type Model=typeof models[number];export type Scope=typeof scopes[number];
export const columns={XGBoost:'XGBoost_RUL',LSTM:'LSTM_RUL',Hybrid_Ensemble:'Ensemble_RUL'} as const;
export type Prediction={engine_id:number;cycle:number;Actual_RUL:number;XGBoost_RUL:number;LSTM_RUL:number;Ensemble_RUL:number};
export const metricKeys=['MAE','RMSE','NASA_Score','Mean_NASA_Score','R2','Prediction_Bias','Late_Prediction_Rate','Number_of_Predictions'] as const;
export type Metric={Model:Model;Scope:Scope}&Record<typeof metricKeys[number],number>;
export type Benchmark={dataset:'FD001';research_only:true;evaluation:string;metrics:Metric[];predictions:Prediction[]};
function require(ok:unknown,msg:string):asserts ok{if(!ok)throw Error('Invalid benchmark: '+msg)}
const finite=(x:unknown):x is number=>typeof x==='number'&&Number.isFinite(x);
const close=(a:number,b:number)=>Math.abs(a-b)<=1e-6*Math.max(1,Math.abs(b));
export function scoped(p:Prediction[],scope:Scope){return p.filter(r=>scope==='Overall'||r.Actual_RUL<=(scope==='RUL<=25'?25:50));}
export function compute(p:Prediction[],model:Model,scope:Scope):Metric{
 const rows=scoped(p,scope),n=rows.length;require(n>1,'scope size');const y=rows.map(r=>r.Actual_RUL),d=rows.map(r=>r[columns[model]]-r.Actual_RUL),sum=(a:number[])=>a.reduce((x,v)=>x+v,0),mean=sum(y)/n,sse=sum(d.map(v=>v*v)),sst=sum(y.map(v=>(v-mean)**2)),score=sum(d.map(v=>Math.expm1(v<0?-v/13:v/10)));require(sst>0,'target variance');return {Model:model,Scope:scope,MAE:sum(d.map(Math.abs))/n,RMSE:Math.sqrt(sse/n),NASA_Score:score,Mean_NASA_Score:score/n,R2:1-sse/sst,Prediction_Bias:sum(d)/n,Late_Prediction_Rate:d.filter(v=>v>0).length/n*100,Number_of_Predictions:n};
}
export function parseBenchmark(value:unknown):Benchmark{
 require(value!==null&&typeof value==='object','response');const b=value as Benchmark;require(b.dataset==='FD001'&&b.research_only===true&&typeof b.evaluation==='string'&&b.evaluation.trim(),'metadata');require(Array.isArray(b.predictions)&&b.predictions.length===100,'100 endpoints required');const ids=new Set<number>();
 for(const r of b.predictions){require(r&&Number.isInteger(r.engine_id)&&r.engine_id>=1&&r.engine_id<=100&&!ids.has(r.engine_id)&&Number.isInteger(r.cycle)&&r.cycle>=1,'endpoint keys');ids.add(r.engine_id);require(['Actual_RUL',...Object.values(columns)].every(k=>finite(r[k as keyof Prediction])&&r[k as keyof Prediction]>=0),'RUL values');require(Math.abs(r.Ensemble_RUL-.55*r.XGBoost_RUL-.45*r.LSTM_RUL)<=.001,'fusion');}
 require(Array.isArray(b.metrics)&&b.metrics.length===9,'nine metrics required');for(const m of models)for(const s of scopes){const found=b.metrics.filter(r=>r&&r.Model===m&&r.Scope===s);require(found.length===1,'metric key');const calculated=compute(b.predictions,m,s);for(const k of metricKeys)require(finite(found[0][k])&&close(found[0][k],calculated[k]),'metric mismatch '+k);}
 return b;
}
