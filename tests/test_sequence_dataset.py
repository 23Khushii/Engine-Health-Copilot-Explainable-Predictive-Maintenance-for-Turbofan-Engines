import torch
from torch.utils.data import DataLoader
from src.preprocessing.sequence_pipeline import SequencePipeline
from src.preprocessing.sequence_dataset import EngineSequenceDataset
from tests.test_sequence_pipeline import history


def test_loader():
    h=history(); b=SequencePipeline(4).fit(h).transform(h,complete_lifetimes=True)
    ds=EngineSequenceDataset(b); item=next(iter(DataLoader(ds,batch_size=5)))
    assert item['inputs'].shape==(5,4,20)
    assert item['lengths'].dtype==torch.int64
    assert item['target'].shape==(5,)
    assert len(ds)==16


def test_unlabeled():
    h=history(); ds=EngineSequenceDataset(SequencePipeline().fit(h).transform(h))
    assert 'target' not in ds[0]
