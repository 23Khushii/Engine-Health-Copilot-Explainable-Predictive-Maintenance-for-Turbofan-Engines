"""Seeded FP32 training with inner validation and best-model checkpoints."""
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.preprocessing.sequence_dataset import EngineSequenceDataset
from .lstm_model import LSTMRegressor
from .lstm_checkpoint import batch_fingerprint, capture_rng, restore_rng, save_checkpoint, load_checkpoint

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
                device=None, checkpoint=None, resume_path=None, resume=False,
                target_scale=1.0, epoch_limit=None):
    if epochs < 1 or patience < 1: raise ValueError('Invalid epoch budget')
    if train.targets is None or (stop is not None and stop.targets is None): raise ValueError('Labels required')
    if stop is not None and set(train.keys.engine_id) & set(stop.keys.engine_id): raise ValueError('Overlapping engines')
    if not np.isfinite(target_scale) or target_scale <= 0: raise ValueError("Invalid target scale")
    if resume and resume_path is None: raise ValueError("Resume path required")
    if epoch_limit is not None and epoch_limit < 1: raise ValueError("Invalid epoch limit")
    seed_everything(seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = LSTMRegressor(train.inputs.shape[-1], hidden_size, num_layers, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(EngineSequenceDataset(train), batch_size=batch_size, shuffle=True, generator=generator)
    best = float('inf'); best_epoch = 0; state = None; history = []
    signature = dict(train=batch_fingerprint(train), stop=batch_fingerprint(stop),
                     hidden_size=hidden_size, num_layers=num_layers, dropout=dropout,
                     batch_size=batch_size, lr=lr, epochs=epochs, patience=patience,
                     seed=seed, device=str(device), target_scale=target_scale,
                     torch_version=str(torch.__version__), numpy_version=np.__version__)
    start = 1
    if resume:
        saved = load_checkpoint(resume_path, signature)
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        best, best_epoch, state, history = (saved[k] for k in ('best','best_epoch','best_state','history'))
        start = saved['epoch'] + 1
        restore_rng(saved['rng'], generator)
    elif resume_path is not None and Path(resume_path).exists():
        raise FileExistsError('Checkpoint exists; explicitly resume or use a new path')
    end = epochs if epoch_limit is None else min(epochs, start + epoch_limit - 1)
    if stop is not None and history and history[-1]['epoch']-best_epoch >= patience:
        end = start - 1
    for epoch in range(start, end+1):
        model.train(); total = 0.
        for b in loader:
            optimizer.zero_grad(set_to_none=True)
            y = model(b['inputs'].to(device), b['lengths'])
            loss = torch.nn.functional.mse_loss(y, b['target'].to(device)/target_scale)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True); optimizer.step()
            total += loss.item()*len(y)
        score = None if stop is None else float(np.sqrt(np.mean((predict(model, stop, device)*target_scale-stop.targets)**2)))
        history.append(dict(epoch=epoch, train_mse=total/len(train.inputs)*target_scale**2, stop_rmse=score))
        if stop is None or score < best:
            best = score if score is not None else best; best_epoch = epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if checkpoint is not None:
                path = Path(checkpoint); path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix+'.tmp')
                torch.save(dict(model_state=state, epoch=epoch, input_size=train.inputs.shape[-1], hidden_size=hidden_size, num_layers=num_layers, dropout=dropout, target_scale=target_scale), tmp); tmp.replace(path)
        if resume_path is not None:
            save_checkpoint(resume_path, dict(version=1, signature=signature, epoch=epoch,
                model=model.state_dict(), optimizer=optimizer.state_dict(), best=best,
                best_epoch=best_epoch, best_state=state, history=history,
                rng=capture_rng(generator, device)))
        if stop is not None and epoch-best_epoch >= patience: break
    model.load_state_dict(state)
    return model, best_epoch, history
