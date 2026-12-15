"""Seeded FP32 training with inner validation and best-model checkpoints."""
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.preprocessing.sequence_dataset import EngineSequenceDataset
from .lstm_model import LSTMRegressor

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def predict(model, batch, device, batch_size=256):
    model.eval(); out = []
    with torch.inference_mode():
        for b in DataLoader(EngineSequenceDataset(batch), batch_size=batch_size):
            out.append(model(b['inputs'].to(device), b['lengths']).cpu().numpy())
    result = np.concatenate(out)
    if not np.isfinite(result).all(): raise FloatingPointError('Nonfinite predictions')
    return result

def train_model(train, stop=None, *, hidden_size=64, num_layers=2, dropout=.2,
                batch_size=128, lr=.001, epochs=100, patience=15, seed=42,
                device=None, checkpoint=None):
    if epochs < 1 or patience < 1: raise ValueError('Invalid epoch budget')
    if train.targets is None or (stop is not None and stop.targets is None): raise ValueError('Labels required')
    if stop is not None and set(train.keys.engine_id) & set(stop.keys.engine_id): raise ValueError('Overlapping engines')
    seed_everything(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = LSTMRegressor(train.inputs.shape[-1], hidden_size, num_layers, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loader = DataLoader(EngineSequenceDataset(train), batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    best = float('inf'); best_epoch = 0; state = None; history = []
    for epoch in range(1, epochs+1):
        model.train(); total = 0.
        for b in loader:
            optimizer.zero_grad(set_to_none=True)
            y = model(b['inputs'].to(device), b['lengths'])
            loss = torch.nn.functional.mse_loss(y, b['target'].to(device))
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
            total += loss.item()*len(y)
        score = None if stop is None else float(np.sqrt(np.mean((predict(model, stop, device)-stop.targets)**2)))
        history.append(dict(epoch=epoch, train_mse=total/len(train.inputs), stop_rmse=score))
        if stop is None or score < best:
            best = score if score is not None else best; best_epoch = epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if checkpoint is not None:
                path = Path(checkpoint); path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix+'.tmp')
                torch.save(dict(model_state=state, epoch=epoch, input_size=train.inputs.shape[-1], hidden_size=hidden_size, num_layers=num_layers, dropout=dropout), tmp); tmp.replace(path)
        if stop is not None and epoch-best_epoch >= patience: break
    model.load_state_dict(state)
    return model, best_epoch, history
