"""Structural checks and engine-level split safeguards."""
import numpy as np
import pandas as pd
from .sequence_pipeline import KEYS, validate_history


def validate_engine_split(train, evaluation):
    train, evaluation = validate_history(train), validate_history(evaluation)
    if set(train.engine_id) & set(evaluation.engine_id):
        raise ValueError("Engine leakage between partitions")


def validate_sequence_batch(batch):
    x, lengths, keys = batch.inputs, batch.lengths, batch.keys
    if x.ndim != 3 or min(x.shape) < 1 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid sequence tensor")
    if lengths.shape != (len(x),) or lengths.dtype != np.int64 or (lengths < 1).any() or (lengths > x.shape[1]).any():
        raise ValueError("Invalid sequence lengths")
    if list(keys.columns) != KEYS or len(keys) != len(x) or keys.duplicated().any():
        raise ValueError("Invalid sequence keys")
    for col in KEYS:
        if not pd.api.types.is_integer_dtype(keys[col]) or keys[col].isna().any() or (keys[col] <= 0).any():
            raise ValueError("Invalid sequence keys")
    if not np.array_equal(lengths, np.minimum(keys.cycle.to_numpy(), x.shape[1])):
        raise ValueError("Lengths inconsistent with cycles")
    if np.any(x[np.arange(x.shape[1])[None,:] >= lengths[:,None]] != 0):
        raise ValueError("Nonzero padding")
    if (batch.actual_rul is None) != (batch.targets is None):
        raise ValueError("Incomplete labels")
    if batch.targets is not None:
        for y in (batch.actual_rul, batch.targets):
            if y.shape != (len(x),) or not np.isfinite(y).all() or (y < 0).any():
                raise ValueError("Invalid labels")
        if (batch.targets > batch.actual_rul).any():
            raise ValueError("Targets exceed actual RUL")
