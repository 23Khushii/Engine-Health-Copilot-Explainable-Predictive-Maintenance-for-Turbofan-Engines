import pandas as pd
import pytest
from tests.test_anomaly_features import history
from src.anomaly_detection.anomaly_inference import persistent_alerts, AnomalyInferenceEngine
from src.anomaly_detection.final_anomaly import train_final

def test_persistence():
    d=pd.DataFrame({'engine_id':[1]*7+[2]*5,'cycle':list(range(1,8))+list(range(1,6)),'Is_Anomalous':[True]*5+[False,True]+[True]*5})
    assert persistent_alerts(d).Persistent_Alert.tolist()==[False]*4+[True,False,False]+[False]*4+[True]

def test_gap():
    with pytest.raises(ValueError):
        persistent_alerts(pd.DataFrame({'engine_id':[1,1],'cycle':[1,3],'Is_Anomalous':[True,True]}))

def test_roundtrip(history,tmp_path):
    _, expected=train_final(history,tmp_path)
    engine=AnomalyInferenceEngine(tmp_path)
    pd.testing.assert_frame_equal(engine.predict(history),expected)
    prefix=history.loc[history.cycle<=3]
    pd.testing.assert_frame_equal(engine.predict(prefix).reset_index(drop=True),expected.loc[expected.cycle<=3].reset_index(drop=True))
    assert len(engine.predict_latest(history))==history.engine_id.nunique()
    with (tmp_path/'anomaly_model.joblib').open('ab') as f: f.write(b'bad')
    with pytest.raises(ValueError,match='checksum'):
        AnomalyInferenceEngine(tmp_path)
