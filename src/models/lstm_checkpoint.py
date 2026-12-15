"""Atomic epoch checkpoints. Load only trusted, locally generated files."""
import hashlib
import random
from pathlib import Path
import numpy as np
import torch


def batch_fingerprint(batch):
    if batch is None:
        return None
    h = hashlib.sha256()
    for a in (batch.inputs, batch.lengths, batch.keys.to_numpy(dtype='int64'), batch.targets, batch.actual_rul):
        if a is None:
            h.update(b'None'); continue
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def capture_rng(generator, device):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), loader=generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)


def restore_rng(state, generator):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); generator.set_state(state['loader'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp); tmp.replace(path)


def load_checkpoint(path, signature):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('version') != 1 or state.get('signature') != signature:
        raise ValueError('Incompatible checkpoint')
    return state
