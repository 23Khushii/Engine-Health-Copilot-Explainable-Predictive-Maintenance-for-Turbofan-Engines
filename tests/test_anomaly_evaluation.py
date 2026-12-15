import pandas as pd
from src.anomaly_detection.anomaly_evaluation import evaluate

def test_proxy_metrics():
    d=pd.DataFrame({"engine_id":[1]*60,"cycle":range(1,61),"Anomaly_Score":range(1,61)})
    m=evaluate(d,30)
    assert m["Early_Alert_Rate"]==0
    assert m["Late_Alert_Rate"]==1
    assert m["Separation"]==1
    assert abs(m["Mean_Progression"]-1)<1e-9
