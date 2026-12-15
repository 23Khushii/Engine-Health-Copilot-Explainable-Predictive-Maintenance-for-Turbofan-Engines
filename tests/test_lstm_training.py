import numpy as np
import pandas as pd
import torch
from src.preprocessing.sequence_pipeline import SequenceBatch
from src.models.lstm_model import LSTMRegressor
from src.models.lstm_training import train_model, predict

def test_padding_invariance():
    model=LSTMRegressor(3).eval(); x=torch.randn(2,5,3); lengths=torch.tensor([2,5]); y=model(x,lengths); x[0,2:]=1000
    torch.testing.assert_close(y,model(x,lengths))

def test_training(tmp_path):
    x=np.zeros((4,3,2),dtype=np.float32); lengths=np.array([1,2,3,3],dtype=np.int64); y=np.array([3,2,1,0],dtype=np.float32)
    batch=SequenceBatch(x,lengths,pd.DataFrame({'engine_id':[1]*4,'cycle':[1,2,3,4]}),y,y.copy())
    model,epoch,history=train_model(batch,epochs=2,batch_size=2,device='cpu',checkpoint=tmp_path/'model.pt')
    assert epoch==2 and len(history)==2 and (tmp_path/'model.pt').exists()
    assert np.isfinite(predict(model,batch,'cpu')).all()
