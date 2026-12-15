"""Tensor dataset; lengths remain explicit for packed LSTM processing."""
import torch
from torch.utils.data import Dataset
from .sequence_validation import validate_sequence_batch


class EngineSequenceDataset(Dataset):
    def __init__(self, batch):
        validate_sequence_batch(batch)
        self.inputs = torch.from_numpy(batch.inputs.copy())
        self.lengths = torch.from_numpy(batch.lengths.copy())
        self.keys = torch.tensor(batch.keys.to_numpy(dtype='int64'))
        self.targets = None if batch.targets is None else torch.tensor(batch.targets, dtype=torch.float32)
        self.actual = None if batch.actual_rul is None else torch.tensor(batch.actual_rul, dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        item = dict(inputs=self.inputs[index], lengths=self.lengths[index], engine_id=self.keys[index,0], cycle=self.keys[index,1])
        if self.targets is not None:
            item.update(target=self.targets[index], actual_rul=self.actual[index])
        return item
