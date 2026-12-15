import numpy as np
import pandas as pd
import pytest
from src.models import feature_experiment as f

@pytest.fixture
def predictions():
    return pd.DataFrame(dict(Experiment='F5_Cap175',Feature_Config='F5',RUL_Cap=175,engine_id=[1,2,3,4],cycle=1,Actual_RUL=[10,25,50,100],Predicted_RUL=[25.,20.,50.,100.]))

@pytest.fixture
def expected(predictions):
    return predictions[['engine_id','cycle','Actual_RUL']].rename(columns={'Actual_RUL':'RUL'})

def test_integrity(predictions,expected):
    f.verify_prediction_integrity(predictions,expected)

def test_multiple_candidates(predictions,expected):
    f.verify_prediction_integrity(pd.concat([predictions,predictions.assign(Experiment='F7_Cap175')]),expected)

@pytest.mark.parametrize('value',[-1,176,np.nan,np.inf,-np.inf])
def test_invalid_predictions(predictions,expected,value):
    predictions.loc[0,'Predicted_RUL']=value
    with pytest.raises(ValueError): f.verify_prediction_integrity(predictions,expected)

def test_duplicate(predictions,expected):
    with pytest.raises(ValueError): f.verify_prediction_integrity(pd.concat([predictions,predictions.iloc[:1]]),expected)

def test_missing_observation(predictions,expected):
    with pytest.raises(AssertionError): f.verify_prediction_integrity(predictions.iloc[:-1],expected)

def test_target_mismatch(predictions,expected):
    predictions.loc[0,'Actual_RUL']+=1
    with pytest.raises(AssertionError): f.verify_prediction_integrity(predictions,expected)

def test_near_failure_metrics(predictions):
    result=f.calculate_near_failure_metrics(predictions).set_index('RUL_Threshold')
    assert result.loc[25,'Number_of_Predictions']==2
    assert result.loc[50,'Number_of_Predictions']==3
    assert result.loc[25,'MAE']==10
    assert result.loc[25,'RMSE']==pytest.approx(np.sqrt(125))
    assert result.loc[25,'Max_Overprediction']==15
    assert result.loc[25,'Mean_Overprediction']==15
    assert result.loc[25,'Overprediction_Above_10_Rate']==50

def test_no_overprediction(predictions):
    predictions['Predicted_RUL']=0
    result=f.calculate_near_failure_metrics(predictions)
    assert (result.Max_Overprediction==0).all()
    assert (result.Mean_Overprediction==0).all()

def test_no_critical_observations(predictions):
    result=f.calculate_near_failure_metrics(predictions[predictions.Actual_RUL>25])
    assert result.RUL_Threshold.tolist()==[50]
