import numpy as np
import pandas as pd
import pytest
from src.preprocessing.sequence_pipeline import SequencePipeline,SENSORS
from src.preprocessing.sequence_artifacts import save_pipeline,load_pipeline
from src.preprocessing.portable_sequence import payload,restore
import json

@pytest.fixture
def history():
    return pd.DataFrame([{'engine_id':e,'cycle':c,**{s: (c+e)*i/7 for i,s in enumerate(SENSORS,1)}} for e in [1,2] for c in range(1,12)])

@pytest.mark.parametrize('mode',['F0','F1','F2','F3'])
def test_frozen_parity(tmp_path,history,mode):
    p=SequencePipeline(5,175,mode).fit(history)
    path=tmp_path/'preprocessing.joblib';save_pipeline(p,path)
    d=payload(p,path); path.with_suffix('.json').write_text(json.dumps(d))
    q=load_pipeline(path);a,b=p.transform(history),q.transform(history)
    np.testing.assert_array_equal(a.inputs,b.inputs);np.testing.assert_array_equal(a.lengths,b.lengths)
    assert a.keys.equals(b.keys)

@pytest.mark.parametrize('change',[lambda d:d.update(source_sha256='bad'),lambda d:d.update(scale=[0]*len(d['scale'])),lambda d:d.update(feature_columns=['invalid']),lambda d:d.update(sensors=['sensor_1','sensor_1'])])
def test_invalid(tmp_path,history,change):
    p=SequencePipeline().fit(history);path=tmp_path/'p.joblib';save_pipeline(p,path);d=payload(p,path);change(d)
    with pytest.raises(ValueError):restore(d,path)
