import numpy as np
import pandas as pd
import pytest
import torch
from src.preprocessing.sequence_pipeline import SequenceBatch
from src.models.lstm_training import train_model


def batch():
    x=np.arange(24,dtype=np.float32).reshape(4,3,2)/24
    x[0,1:]=0; x[1,2:]=0
    y=np.array([3,2,1,0],dtype=np.float32)
    return SequenceBatch(x,np.array([1,2,3,3]),pd.DataFrame({'engine_id':[1]*4,'cycle':[1,2,3,4]}),y,y.copy())


def test_resume(tmp_path):
    b=batch(); kw=dict(epochs=4,batch_size=2,hidden_size=4,device='cpu',target_scale=4.)
    full,e,h=train_model(b,**kw)
    path=tmp_path/'resume.pt'
    train_model(b,**kw,resume_path=path,epoch_limit=2)
    resumed,e2,h2=train_model(b,**kw,resume_path=path,resume=True)
    assert e==e2 and h==h2
    for k,v in full.state_dict().items(): torch.testing.assert_close(v,resumed.state_dict()[k],rtol=0,atol=0)


def test_incompatible(tmp_path):
    b=batch(); path=tmp_path/'resume.pt'
    train_model(b,epochs=2,hidden_size=4,device='cpu',resume_path=path,epoch_limit=1)
    with pytest.raises(ValueError,match='Incompatible'):
        train_model(b,epochs=3,hidden_size=4,device='cpu',resume_path=path,resume=True)
    with pytest.raises(FileExistsError):
        train_model(b,epochs=2,hidden_size=4,device='cpu',resume_path=path)
