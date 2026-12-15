"""Causal regression using the last valid recurrent state."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.)
        self.head = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))
    def forward(self, inputs, lengths):
        if inputs.ndim != 3 or lengths.shape != (inputs.shape[0],) or lengths.dtype != torch.int64:
            raise ValueError('Invalid input or length shape/type')
        lengths = lengths.cpu()
        if (lengths < 1).any() or (lengths > inputs.shape[1]).any():
            raise ValueError('Invalid sequence lengths')
        _, (h, _) = self.lstm(pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False))
        return self.head(h[-1]).squeeze(-1)
