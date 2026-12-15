import numpy as np
import pandas as pd
import pytest
from src.models import weighted_xgboost as w
from src.models.rul_target_experiment import train_experiment_fold

@pytest.fixture
def fold():
    def rows(ids):
        return pd.DataFrame([(i,c,120-10*c,float(c)+i*.01) for i in ids for c in range(1,13)],columns=['engine_id','cycle','RUL','feature'])
    return dict(fold_id=1,inner_train=rows([1,2]),inner_stop=rows([3]),outer_train=rows([1,2,3]),outer_eval=rows([4,5]),inner_features=['feature'],outer_features=['feature'])

def test_valid_fold(fold):
    w.validate_weighted_fold_data(fold)

@pytest.mark.parametrize('key',['fold_id','inner_train','inner_stop','outer_train','outer_eval','inner_features','outer_features'])
def test_missing_key(fold,key):
    del fold[key]
    with pytest.raises(ValueError): w.validate_weighted_fold_data(fold)

@pytest.mark.parametrize('features',[[],['feature','feature'],['RUL'],['engine_id'],['missing'],['sample_weight']])
def test_invalid_features(fold,features):
    fold['inner_features']=features
    with pytest.raises(ValueError): w.validate_weighted_fold_data(fold)

@pytest.mark.parametrize('partition',['inner_train','inner_stop','outer_train','outer_eval'])
@pytest.mark.parametrize('kind',['empty','duplicate','nonfinite','negative_rul'])
def test_invalid_partition(fold,partition,kind):
    d=fold[partition]
    if kind=='empty': d=d.iloc[:0]
    elif kind=='duplicate': d=pd.concat([d,d.iloc[:1]])
    elif kind=='nonfinite': d.loc[0,'feature']=np.inf
    else: d.loc[0,'RUL']=-1
    fold[partition]=d
    with pytest.raises(ValueError): w.validate_weighted_fold_data(fold)

def test_inner_overlap(fold):
    fold['inner_stop']=fold['inner_train'].copy()
    with pytest.raises(ValueError): w.validate_weighted_fold_data(fold)

def test_outer_overlap(fold):
    fold['outer_eval']=fold['outer_train'].copy()
    with pytest.raises(ValueError): w.validate_weighted_fold_data(fold)

def test_inner_target_mismatch(fold):
    fold['inner_train'].loc[0,'RUL']+=1
    with pytest.raises(AssertionError): w.validate_weighted_fold_data(fold)

@pytest.mark.parametrize('params',[{'objective':'reg:absoluteerror'},{'eval_metric':'mae'},{'device':'cuda'},{'n_estimators':0},{'n_estimators':True},{'n_estimators':1.5},{'early_stopping_rounds':0},{'early_stopping_rounds':3000}])
def test_invalid_parameters(params):
    with pytest.raises(ValueError): w.prepare_training_parameters(params)

def test_parameters_not_mutated():
    p={'n_estimators':12,'early_stopping_rounds':3,'verbosity':1}
    result=w.prepare_training_parameters(p)
    assert result['verbosity']==0 and p['verbosity']==1

@pytest.mark.parametrize('name',['W0','W1','W2','W3','W4'])
def test_training_weights(fold,name):
    weights,stats=w.prepare_training_weights(fold['outer_train'],name)
    assert len(weights)==36
    assert weights.mean()==pytest.approx(1)
    assert 0<stats['Effective_Sample_Size_Ratio']<=100.000001
    if name=='W0': np.testing.assert_array_equal(weights,np.ones(36))
    else: assert weights[-1]>weights[0]

def test_missing_uncapped_target(fold):
    with pytest.raises(ValueError): w.prepare_training_weights(fold['outer_train'].drop(columns='RUL'))

@pytest.fixture
def params():
    return dict(n_estimators=12,early_stopping_rounds=3,n_jobs=1,max_depth=2,min_child_weight=1,gamma=0,subsample=1.,colsample_bytree=1.)

@pytest.mark.parametrize('name',['W0','W2','W4'])
def test_real_weighted_training(fold,params,name):
    result,pred,summary=w.train_weighted_experiment_fold(fold,175,name,params)
    assert 1<=result['Number_of_Trees']<=12
    assert result['Weighting_Config']==name
    assert len(pred)==24
    assert pred.Predicted_RUL.between(0,175).all()
    assert result['RMSE']==pytest.approx(np.sqrt(np.mean((pred.Actual_RUL-pred.Predicted_RUL)**2)))
    assert summary.Weight_Percentage.sum()==pytest.approx(100)

def test_unweighted_reference(fold,params):
    _,a,_=w.train_weighted_experiment_fold(fold,175,'W0',params)
    _,b=train_experiment_fold(fold,175,params)
    np.testing.assert_allclose(a.Predicted_RUL,b.Predicted_RUL,rtol=1e-6,atol=1e-6)
