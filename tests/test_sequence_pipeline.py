import numpy as np
import pandas as pd
import pytest
from src.preprocessing.sequence_pipeline import SequencePipeline, SENSORS


def history(ids=(1,2), n=8):
    return pd.DataFrame([dict(engine_id=e, cycle=c, **{s: (0 if i==0 else e*10+c*i) for i,s in enumerate(SENSORS)}) for e in ids for c in range(1,n+1)])


def test_shapes_labels_padding():
    h=history(); p=SequencePipeline(4,3).fit(h); b=p.transform(h,complete_lifetimes=True)
    assert b.inputs.shape==(16,4,20)
    assert b.lengths.tolist()==[1,2,3,4,4,4,4,4]*2
    assert b.actual_rul.tolist()==list(range(7,-1,-1))*2
    assert b.targets.max()==3
    assert not b.inputs[0,1:].any()


@pytest.mark.parametrize('length',[1,3,8,20,75])
def test_prefix_and_engine_isolation(length):
    h=history(); p=SequencePipeline(length).fit(h)
    b=p.transform(h)
    prefix=p.transform(h[(h.engine_id==2)&(h.cycle<=5)])
    np.testing.assert_array_equal(b.inputs[8:13],prefix.inputs)
    np.testing.assert_array_equal(b.lengths[8:13],prefix.lengths)


def test_points_and_no_labels():
    h=history(); p=SequencePipeline().fit(h); b=p.transform(h,h.iloc[[10,2]])
    assert b.keys.engine_id.tolist()==[1,2]
    assert b.actual_rul is None and b.targets is None
    np.testing.assert_array_equal(b.inputs,p.transform(h).inputs[[2,10]])


def test_scaler_not_refitted():
    p=SequencePipeline().fit(history()); before=p.scaler.mean_.copy()
    p.transform(history((3,4)))
    np.testing.assert_array_equal(before,p.scaler.mean_)


@pytest.mark.parametrize('bad',[0,-1,True,1.5])
def test_bad_length(bad):
    with pytest.raises(ValueError): SequencePipeline(bad)


def test_invalid_histories():
    h=history(); p=SequencePipeline().fit(h)
    for bad in [h.iloc[1:],pd.concat([h,h]),h.drop(columns='sensor_1'),h.assign(sensor_2=np.nan)]:
        with pytest.raises(ValueError): p.transform(bad)
