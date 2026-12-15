import numpy as np
from src.anomaly_detection.isolation_forest import AnomalyModel
from tests.test_anomaly_features import history

def test_fit_predict(history):
    m=AnomalyModel("A3",20,10).fit(history)
    out=m.predict(history)
    assert len(out)==len(history)
    assert np.isfinite(out.Anomaly_Score).all()
    assert m.threshold(99)>=m.threshold(95)
    assert (out.Is_Anomalous==(out.Anomaly_Score>out.Anomaly_Threshold)).all()

def test_reference_only(history):
    a=AnomalyModel("A2",20,10).fit(history)
    changed=history.copy(); changed.loc[changed.cycle>20,"sensor_2"]+=10000
    b=AnomalyModel("A2",20,10).fit(changed)
    np.testing.assert_array_equal(a.reference_scores,b.reference_scores)
