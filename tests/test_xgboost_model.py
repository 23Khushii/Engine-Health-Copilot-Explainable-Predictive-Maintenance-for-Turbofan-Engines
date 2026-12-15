import numpy as np
import pandas as pd
import pytest
from src.models import xgboost_model as x

@pytest.fixture
def datasets():
    def rows(ids):
        d=pd.DataFrame([(i,c,20-c,float(c)) for i in ids for c in range(1,21)],columns=['engine_id','cycle','RUL','feature'])
        d['RUL_capped']=d.RUL.clip(upper=15)
        return d
    train,val=rows([1,2]),rows([3,4])
    return train,val,val.groupby('engine_id').head(1).copy()

def test_valid_data(datasets):
    x.validate_model_data(*datasets,['feature'],15)

@pytest.mark.parametrize('features',[[],['feature','feature'],['engine_id'],['RUL'],['RUL_capped'],['missing']])
def test_invalid_features(datasets,features):
    with pytest.raises(ValueError): x.validate_model_data(*datasets,features,15)

@pytest.mark.parametrize('cap',[0,-1,np.inf,np.nan])
def test_invalid_cap(datasets,cap):
    with pytest.raises(ValueError): x.validate_model_data(*datasets,['feature'],cap)

@pytest.mark.parametrize('kind',['empty','duplicate','nonfinite','negative_target','wrong_cap'])
def test_invalid_training_data(datasets,kind):
    train,val,bench=datasets
    if kind=='empty': train=train.iloc[:0]
    elif kind=='duplicate': train=pd.concat([train,train.iloc[:1]])
    elif kind=='nonfinite': train.loc[0,'feature']=np.inf
    elif kind=='negative_target': train.loc[0,'RUL']=-1
    else: train.loc[0,'RUL_capped']=0
    with pytest.raises(ValueError): x.validate_model_data(train,val,bench,['feature'],15)

def test_engine_leakage(datasets):
    train,val,bench=datasets
    val.loc[val.engine_id==3,'engine_id']=1
    with pytest.raises(ValueError): x.validate_model_data(train,val,bench,['feature'],15)

def test_benchmark_mismatch(datasets):
    train,val,bench=datasets
    bench.loc[bench.index[0],'feature']+=1
    with pytest.raises(ValueError): x.validate_model_data(train,val,bench,['feature'],15)

def test_benchmark_missing_engine(datasets):
    train,val,bench=datasets
    with pytest.raises(ValueError): x.validate_model_data(train,val,bench.iloc[:1],['feature'],15)

@pytest.fixture
def trained(datasets):
    train,val,bench=datasets
    model,runtime=x.train_xgboost(train,val,['feature'],dict(n_estimators=12,early_stopping_rounds=3,n_jobs=1,max_depth=2,min_child_weight=1,gamma=0))
    return model,runtime,bench

def test_training_and_evaluation(trained):
    model,runtime,bench=trained
    result,pred=x.evaluate_xgboost(model,bench,['feature'],15,runtime)
    assert 1<=result['Number_of_Trees_Used']<=12
    assert len(pred)==2
    assert pred.Predicted_RUL.between(0,15).all()
    assert result['RMSE']==pytest.approx(np.sqrt(np.mean((pred.Actual_RUL-pred.Predicted_RUL)**2)))

def test_feature_importance(trained):
    model,_,_=trained
    result=x.extract_feature_importance(model,['feature'])
    assert result.Feature.tolist()==['feature']
    assert result.Gain.ge(0).all()
    assert result.Normalized_Gain.sum()==pytest.approx(1 if result.Gain.sum()>0 else 0)
