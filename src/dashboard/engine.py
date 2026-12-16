"""Validate individual engine responses. Never recompute predictions."""
from dataclasses import dataclass
import json
import math
import re

import pandas as pd
from .client import DashboardError
from .fleet import HEALTH_STATES

HORIZONS = (10, 25, 50)
RISK_STATES = ('Minimal', 'Low', 'Moderate', 'High', 'Critical')
NUMBERS = ('XGBoost_RUL', 'LSTM_RUL', 'Ensemble_RUL', 'Model_Disagreement',
           'Target_Coverage', 'RUL_Lower', 'RUL_Upper', 'Interval_Width',
           'Anomaly_Score', 'Anomaly_Threshold', 'RUL_Health', 'Anomaly_Health',
           'Conservative_Health', 'Health_Index', 'Risk_10', 'Risk_25', 'Risk_50')
FLAGS = ('Is_Anomalous', 'Persistent_Alert')
LABELS = ('Health_Status', 'Health_Configuration', 'Risk_Method',
          'Risk_Category_10', 'Risk_Category_25', 'Risk_Category_50')
FIELDS = ('engine_id', 'cycle') + NUMBERS + FLAGS + LABELS


def require(ok, message):
    if not ok:
        raise DashboardError('Invalid engine response: ' + message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def close(a, b, atol=.001):
    return math.isclose(a, b, rel_tol=0, abs_tol=atol)


def assessment(row, engine_id):
    require(isinstance(row, dict) and all(k in row for k in FIELDS), 'missing assessment fields')
    require(type(engine_id) is int and engine_id > 0 and type(row['engine_id']) is int and row['engine_id'] == engine_id, 'engine ID mismatch')
    require(type(row['cycle']) is int and row['cycle'] > 0, 'invalid cycle')
    require(all(number(row[k]) for k in NUMBERS), 'nonfinite or nonnumeric value')
    require(all(type(row[k]) is bool for k in FLAGS), 'invalid anomaly flag')
    require(all(isinstance(row[k],str) for k in LABELS), 'invalid category type')
    require(row['Health_Configuration']=='H6' and row['Risk_Method']=='R2' and close(row['Target_Coverage'],.9,1e-9), 'unexpected configuration')
    require(0 <= row['RUL_Lower'] <= row['Ensemble_RUL'] <= row['RUL_Upper'], 'invalid RUL bounds')
    require(all(0 <= row[k] <= 175+1e-6 for k in ('XGBoost_RUL','LSTM_RUL','Ensemble_RUL')), 'invalid model RUL')
    require(close(row['Ensemble_RUL'], .55*row['XGBoost_RUL']+.45*row['LSTM_RUL']), 'hybrid mismatch')
    require(close(row['Model_Disagreement'], abs(row['XGBoost_RUL']-row['LSTM_RUL'])), 'disagreement mismatch')
    require(close(row['Interval_Width'],row['RUL_Upper']-row['RUL_Lower']), 'interval width mismatch')
    require(0 <= row['Anomaly_Score'] <= 1 and 0 < row['Anomaly_Threshold'] < 1, 'invalid anomaly score or threshold')
    require(row['Is_Anomalous']==(row['Anomaly_Score']>row['Anomaly_Threshold']) and (not row['Persistent_Alert'] or row['Is_Anomalous']), 'inconsistent anomaly flags')
    require(all(0 <= row[k] <= 100 for k in ('RUL_Health','Anomaly_Health','Conservative_Health','Health_Index')), 'invalid health score')
    require(row['Health_Status']==HEALTH_STATES[min(4,int(row['Health_Index']/20))], 'health band mismatch')
    require(0 <= row['Risk_10'] <= row['Risk_25']+1e-10 and row['Risk_25'] <= row['Risk_50']+1e-10 and all(0 <= row[f'Risk_{h}'] <= 100 for h in HORIZONS), 'invalid risk scores')
    require(all(row[f'Risk_Category_{h}']==RISK_STATES[min(4,int(row[f'Risk_{h}']/20))] for h in HORIZONS), 'risk band mismatch')
    return {k: row[k] for k in FIELDS}


def match(left, right):
    require(all(left[k]==right[k] for k in ('engine_id','cycle')+FLAGS+LABELS), 'assessment identity or category differs')
    require(all(close(left[k],right[k]) for k in NUMBERS), 'assessment values differ beyond 0.001')


@dataclass(frozen=True)
class EngineSnapshot:
    latest: dict
    history: pd.DataFrame


def parse_engine(latest, history, engine_id):
    latest=assessment(latest,engine_id)
    require(isinstance(history,dict) and type(history.get('engine_id')) is int and history['engine_id']==engine_id,'history ID mismatch')
    rows=history.get('history')
    require(isinstance(rows,list) and len(rows)>0 and type(history.get('observations')) is int and history['observations']==len(rows),'invalid history count')
    rows=[assessment(row,engine_id) for row in rows]
    require([r['cycle'] for r in rows]==list(range(1,len(rows)+1)), 'history must contain ordered contiguous observed cycles')
    match(latest,rows[-1])
    return EngineSnapshot(latest,pd.DataFrame(rows))


def load_engine(client,engine_id):
    return parse_engine(client.engine(engine_id),client.engine_history(engine_id),engine_id)


def parse_explanation(payload, snapshot):
    """Verify full additive reconciliation, not just top-k displayed features."""
    require(isinstance(payload,dict),'missing explanation')
    a=assessment(payload.get('assessment'),snapshot.latest['engine_id']); match(snapshot.latest,a)
    x,h=(payload.get(k) for k in ('xgboost','hybrid'))
    fields_x=('Base_RUL','Raw_RUL','Reconstructed_RUL','Predicted_RUL','Clipping_Adjustment')
    fields_h=('Weighted_XGB_Baseline','Weighted_XGB_Clipping','Weighted_LSTM_Output','Hybrid_RUL','Reconstructed_Hybrid')
    for obj,fields in ((x,fields_x),(h,fields_h)):
        require(isinstance(obj,dict) and all(number(obj.get(k)) for k in fields),'missing reconciliation values')
        require(all(type(obj.get(k)) is int and obj[k]==a[k] for k in ('engine_id','cycle')),'explanation key mismatch')
    maps=[payload.get(k) for k in ('feature_shap','weighted_feature_shap','feature_values','sensor_shap')]
    require(all(isinstance(m,dict) and m and all(isinstance(k,str) and k and number(v) for k,v in m.items()) for m in maps),'invalid attribution map')
    raw,weighted,values,sensors=maps
    require(raw.keys()==weighted.keys()==values.keys(),'feature sets differ')
    require(all(close(weighted[k],.55*v,1e-7) for k,v in raw.items()),'weighted contribution mismatch')
    grouped={}
    for name,v in raw.items():
        m=re.match(r'^sensor_(\d+)(?:_|$)',name); key='sensor_'+m.group(1) if m else name
        grouped[key]=grouped.get(key,0)+v
    require(sensors.keys()==grouped.keys() and all(close(sensors[k],v,1e-7) for k,v in grouped.items()),'sensor aggregation mismatch')
    require(close(x['Base_RUL']+math.fsum(raw.values()),x['Raw_RUL']) and close(x['Reconstructed_RUL'],x['Raw_RUL']), 'raw SHAP additivity mismatch')
    require(close(x['Raw_RUL']+x['Clipping_Adjustment'],x['Predicted_RUL']) and close(x['Predicted_RUL'],a['XGBoost_RUL']), 'clipping mismatch')
    require(close(h['Weighted_XGB_Baseline'],.55*x['Base_RUL']) and close(h['Weighted_XGB_Clipping'],.55*x['Clipping_Adjustment']) and close(h['Weighted_LSTM_Output'],.45*a['LSTM_RUL']), 'hybrid component mismatch')
    total=h['Weighted_XGB_Baseline']+math.fsum(weighted.values())+h['Weighted_XGB_Clipping']+h['Weighted_LSTM_Output']
    require(close(total,h['Reconstructed_Hybrid']) and close(h['Reconstructed_Hybrid'],h['Hybrid_RUL']) and close(h['Hybrid_RUL'],a['Ensemble_RUL']), 'hybrid additivity mismatch')
    require(isinstance(payload.get('limitation'),str) and bool(payload['limitation'].strip()),'missing attribution limitation')
    return payload


def top_attributions(mapping, count=10):
    require(type(count) is int and count>0,'invalid top-k')
    return sorted(mapping.items(),key=lambda kv:(-abs(kv[1]),kv[0]))[:count]


def history_csv(snapshot):
    return snapshot.history.to_csv(index=False).encode('utf-8-sig')


def assessment_json(snapshot):
    return json.dumps(snapshot.latest,indent=2,allow_nan=False).encode('utf-8')
