import numpy as np
import pandas as pd
from src.explainability.sensor_aggregation import aggregate_sensors, global_importance
from src.explainability.shap_engine import ShapEngine
from src.explainability.hybrid_explainer import reconcile
from src.preprocessing.data_loader import load_dataset

def test_sensor_sum():
    v=pd.DataFrame({'sensor_1':[2.], 'sensor_1_diff':[-1.], 'sensor_11':[3.], 'cycle_scaled':[4.]})
    a=aggregate_sensors(v)
    assert a.iloc[0].to_dict()=={'sensor_1':1.,'sensor_11':3.,'cycle_scaled':4.}
    assert global_importance(a).iloc[0].Feature=='cycle_scaled'

def test_reconciliation():
    s=pd.DataFrame({'engine_id':[1],'cycle':[2],'Base_RUL':[100.],'Raw_RUL':[-5.],'Predicted_RUL':[0.],'Clipping_Adjustment':[5.]})
    h=pd.DataFrame({'engine_id':[1],'cycle':[2],'XGBoost_RUL':[0.],'LSTM_RUL':[20.],'Ensemble_RUL':[9.]})
    r,_=reconcile(s,pd.DataFrame({'sensor_1':[-105.]}),h)
    np.testing.assert_allclose(r.Reconstructed_Hybrid,[9.])

def test_real_model_causality():
    d=load_dataset('FD001','train'); d=d.loc[d.engine_id==1].head(35)
    e=ShapEngine(); s,x,v=e.explain(d,latest=False); p,px,pv=e.explain(d.head(30),latest=False)
    assert v.shape==(35,76)
    np.testing.assert_allclose(v.iloc[:30],pv,atol=.001,rtol=1e-5)
    np.testing.assert_allclose(s.Raw_RUL,s.Reconstructed_RUL,atol=.001,rtol=1e-5)
