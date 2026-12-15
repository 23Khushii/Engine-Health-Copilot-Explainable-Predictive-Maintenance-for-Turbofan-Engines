import numpy as np
import pandas as pd
import pytest
from src.models import weighting_experiment as w

@pytest.fixture
def predictions():
    return pd.DataFrame(dict(Experiment='B0_W0',Candidate='B0',Weighting_Config='W0',engine_id=[1,2,3,4,5,6,7],cycle=1,Actual_RUL=[0,25,26,50,51,100,101],Predicted_RUL=[0,40,26,50,51,100,101]))

def test_stage_boundaries(predictions):
    result=w.calculate_stage_metrics(predictions).set_index('Degradation_Stage')
    assert result.Number_of_Predictions.to_dict()=={'Critical':2,'Near_Failure':2,'Degradation':2,'Early_Life':1}
    assert result.loc['Critical','MAE']==pytest.approx(7.5)
    assert result.loc['Critical','Maximum_Overprediction']==15
    assert result.loc['Critical','Overprediction_Above_10_Rate']==50
    assert result.loc['Critical','Overprediction_Above_20_Rate']==0

def test_pareto_selection():
    d=pd.DataFrame([[1,2,3,4],[2,3,4,5],[2,1,3,4],[1,2,3,4]],columns=['RMSE','MAE','Mean_NASA_Score','Critical_RMSE'])
    original=d.copy()
    assert w.identify_pareto_candidates(d).Pareto_Optimal.tolist()==[True,False,True,True]
    pd.testing.assert_frame_equal(d,original)

@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_invalid_pareto(value):
    d=pd.DataFrame([[value,1,1,1]],columns=['RMSE','MAE','Mean_NASA_Score','Critical_RMSE'])
    with pytest.raises(ValueError): w.identify_pareto_candidates(d)

def test_prediction_integrity(predictions):
    expected=predictions[['engine_id','cycle','Actual_RUL']].rename(columns={'Actual_RUL':'RUL'})
    w.verify_experiment_predictions(predictions,expected)

@pytest.mark.parametrize('value',[-1,176,np.nan,np.inf])
def test_invalid_predictions(predictions,value):
    expected=predictions[['engine_id','cycle','Actual_RUL']].rename(columns={'Actual_RUL':'RUL'})
    predictions['Predicted_RUL']=predictions.Predicted_RUL.astype(float)
    predictions.loc[0,'Predicted_RUL']=value
    with pytest.raises(ValueError): w.verify_experiment_predictions(predictions,expected)
