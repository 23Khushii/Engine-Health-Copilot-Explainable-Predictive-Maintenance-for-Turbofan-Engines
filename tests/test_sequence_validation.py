import pytest
from src.preprocessing.sequence_pipeline import SequencePipeline
from src.preprocessing.sequence_validation import validate_engine_split, validate_sequence_batch
from tests.test_sequence_pipeline import history


def test_split():
    validate_engine_split(history((1,)),history((2,)))
    with pytest.raises(ValueError): validate_engine_split(history(),history((2,)))


@pytest.mark.parametrize('corruption',['padding','length','nan','target','duplicate'])
def test_corruption(corruption):
    h=history(); b=SequencePipeline(4).fit(h).transform(h,complete_lifetimes=True)
    validate_sequence_batch(b)
    if corruption=='padding': b.inputs[0,2,0]=1
    elif corruption=='length': b.lengths[0]=0
    elif corruption=='nan': b.inputs[0,0,0]=float('nan')
    elif corruption=='target': b.targets[0]=100
    else: b.keys.iloc[1]=b.keys.iloc[0]
    with pytest.raises(ValueError): validate_sequence_batch(b)
