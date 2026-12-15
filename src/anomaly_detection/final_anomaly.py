"""Refit the frozen development-selected detector on FD001 training engines."""
import json
from pathlib import Path
import joblib
import sklearn
import numpy as np
import pandas as pd
from src.preprocessing.data_loader import load_dataset
from .isolation_forest import AnomalyModel
from .anomaly_features import features
from .anomaly_inference import DEFAULT_DIR, digest, AnomalyInferenceEngine, persistent_alerts

def train_final(history, output=DEFAULT_DIR):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    model = AnomalyModel(mode='A3',reference_cycles=20,n_estimators=200,seed=42).fit(history)
    reference = history.loc[history.cycle<=20]
    _, x = features(reference,model.sensors,model.mode)
    path = output/'anomaly_model.joblib'
    tmp = output/'anomaly_model.tmp'
    joblib.dump(model,tmp); tmp.replace(path)
    metadata = dict(dataset='FD001',mode='A3',reference_cycles=20,rolling_window=10,n_estimators=200,seed=42,percentile=99,persistence=5,threshold=model.threshold(99),training_engines=int(history.engine_id.nunique()),training_rows=len(history),reference_rows=len(reference),sensors=model.sensors,feature_columns=list(x.columns),sklearn_version=sklearn.__version__,sha256=digest(path))
    tmp = output/'metadata.tmp'
    tmp.write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(output/'model_metadata.json')
    expected = persistent_alerts(model.predict(history,percentile=99),5)
    actual = AnomalyInferenceEngine(output).predict(history)
    pd.testing.assert_frame_equal(expected,actual)
    return metadata,actual

def main():
    history=load_dataset('FD001','train')
    if history.engine_id.nunique()!=100 or len(history)!=20631:
        raise ValueError('Unexpected FD001 training dataset')
    metadata,scores=train_final(history)
    report=Path('reports/FD001/final_anomaly'); report.mkdir(parents=True,exist_ok=True)
    (report/'training_summary.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    scores.to_csv(report/'training_scores.csv',index=False)
    print(json.dumps(metadata,indent=2)); print('Artifact round-trip verification passed')

if __name__=='__main__':
    main()
