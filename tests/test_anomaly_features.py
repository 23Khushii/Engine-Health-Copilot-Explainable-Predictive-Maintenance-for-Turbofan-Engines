import numpy as np
import pandas as pd
import pytest
from src.anomaly_detection.anomaly_features import features, MODES

@pytest.fixture
def history():
    return pd.DataFrame([dict(engine_id=e,cycle=c,**{f"setting_{i}":0. for i in range(1,4)},**{f"sensor_{i}":float(c*i+e) for i in range(1,22)}) for e in (1,2) for c in range(1,41)])

@pytest.mark.parametrize("mode",MODES)
def test_prefix(history,mode):
    sensors=["sensor_2","sensor_3"]
    keys,x=features(history,sensors,mode)
    _,prefix=features(history[history.cycle<=15],sensors,mode)
    np.testing.assert_allclose(x.loc[keys.cycle<=15],prefix)

@pytest.mark.parametrize("mode",MODES)
def test_engine_isolation(history,mode):
    keys,x=features(history,["sensor_2"],mode)
    _,single=features(history[history.engine_id==2],["sensor_2"],mode)
    np.testing.assert_allclose(x.loc[keys.engine_id==2],single)
