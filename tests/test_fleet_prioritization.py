import pandas as pd
import pytest
from src.fleet_prioritization.ranking import rank,allocate,METHODS
from src.fleet_prioritization.inference import FleetPrioritizationEngine
@pytest.fixture
def fleet():
    return pd.DataFrame(dict(engine_id=[2,1,3],Ensemble_RUL=[100,8,40],RUL_Lower=[60,2,20],Health_Index=[90,5,30],Risk_10=[0,60,0],Risk_25=[0,90,20],Risk_50=[0,100,70],Persistent_Alert=[False,True,False]))
@pytest.mark.parametrize('method',METHODS)
def test_rank(fleet,method):
    s=rank(fleet,method); assert s.engine_id.tolist()==[1,3,2]; assert s.Fleet_Rank.tolist()==[1,2,3]; assert rank(fleet.sample(frac=1,random_state=1),method).equals(s)
def test_capacity(fleet):
    s=rank(fleet); assert allocate(s,1).Selected_For_Review.sum()==1; assert allocate(s,0).Priority_Tier.equals(s.Priority_Tier)
    with pytest.raises(ValueError): allocate(s,4)
def test_invalid(fleet):
    with pytest.raises(ValueError): rank(pd.concat([fleet,fleet]))
    fleet.loc[0,'Risk_10']=99
    with pytest.raises(ValueError): rank(fleet)
def test_tiers(fleet):
    s=rank(fleet); assert s.Priority_Tier.tolist()==[1,3,5]; assert 'RISK10' in s.Reason_Codes.iloc[0]
def test_inference(fleet):
    class Fake:
        def predict_latest(self,history): return fleet
    s=FleetPrioritizationEngine(risk=Fake()).predict_latest(None,2); assert s.Selected_For_Review.sum()==2; assert s.Ranking_Method.eq('P1').all()
