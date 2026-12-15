import numpy as np
import pandas as pd
import pytest
from src.models import rul_target_experiment as r

@pytest.fixture
def processed():
    return pd.DataFrame(dict(engine_id=[1,1,2],cycle=[1,2,1],RUL=[10,9,20],feature=[.1,.2,.3]))

def test_select_evaluation_rows(processed):
    points=processed.iloc[[2,0]][['engine_id','cycle','RUL']]
    result=r.select_evaluation_rows(processed,points)
    assert result.engine_id.tolist()==[2,1]
    assert result.feature.tolist()==[.3,.1]
    assert 'RUL_expected' not in result

def test_missing_evaluation_row(processed):
    points=pd.DataFrame(dict(engine_id=[999],cycle=[1],RUL=[10]))
    with pytest.raises(ValueError): r.select_evaluation_rows(processed,points)

def test_evaluation_target_mismatch(processed):
    points=processed.iloc[:1][['engine_id','cycle','RUL']].copy()
    points['RUL']=999
    with pytest.raises(AssertionError): r.select_evaluation_rows(processed,points)

def test_duplicate_evaluation_keys(processed):
    points=processed.iloc[[0,0]][['engine_id','cycle','RUL']]
    with pytest.raises(pd.errors.MergeError): r.select_evaluation_rows(processed,points)

@pytest.fixture
def reports():
    pred=pd.DataFrame(dict(Experiment='Cap_175',engine_id=[1,1,2],cycle=[1,2,1],Actual_RUL=[10,9,20],Predicted_RUL=[12,11,24],Squared_Error=[4,4,16],RUL_Range='0-25'))
    folds=pd.DataFrame(dict(Experiment='Cap_175',RMSE=[2.,4.],Number_of_Trees=[10,20],Training_Time_Seconds=[1.,2.]))
    return pred,folds

def test_pooled_and_engine_balanced_metrics(reports):
    result=r.summarize_experiments(*reports).iloc[0]
    assert result.RMSE==pytest.approx(np.sqrt(8))
    assert result.Engine_Balanced_RMSE==pytest.approx(np.sqrt(10))
    assert result.Unique_Engines==2
    assert result.Fold_RMSE_Mean==3
    assert result.Mean_Number_of_Trees==15
    assert result.Total_Training_Time_Seconds==3

def test_duplicate_predictions(reports):
    pred,folds=reports
    with pytest.raises(ValueError): r.summarize_experiments(pd.concat([pred,pred.iloc[:1]]),folds)

def test_range_metrics(reports):
    result=r.summarize_rul_ranges(reports[0]).iloc[0]
    assert result.RUL_Range=='0-25'
    assert result.Number_of_Predictions==3
    assert result.RMSE==pytest.approx(np.sqrt(8))
