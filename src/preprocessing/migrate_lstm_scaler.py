"""One-time migration: preserve trained parameters, verify before activating JSON."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .portable_sequence import payload, restore
from .data_loader import load_dataset

ROOT = Path(__file__).resolve().parents[2]


def main():
    from src.models.lstm_inference import LSTMInferenceEngine
    folder = ROOT/'models/FD001/final_lstm'
    original = folder/'preprocessing.joblib'
    target = original.with_suffix('.json')
    if target.exists():
        raise SystemExit('Portable scaler already exists. To re-migrate, back it up and remove it first.')
    engine = LSTMInferenceEngine(folder)
    old = engine.pipeline
    data = payload(old, original)
    new = restore(data, original)
    history = load_dataset('FD001', 'test')
    old_batch = old.transform(history)
    new_batch = new.transform(history)
    if not old_batch.keys.equals(new_batch.keys):
        raise ValueError('Sequence keys changed')
    np.testing.assert_array_equal(old_batch.lengths, new_batch.lengths)
    np.testing.assert_array_equal(old_batch.inputs, new_batch.inputs)
    before = engine.predict_latest(history)
    engine.pipeline = new
    after = engine.predict_latest(history)
    if not before[['engine_id','cycle']].equals(after[['engine_id','cycle']]):
        raise ValueError('Prediction keys changed')
    np.testing.assert_allclose(before[['Raw_Predicted_RUL','Predicted_RUL']], after[['Raw_Predicted_RUL','Predicted_RUL']], atol=.001, rtol=0)
    saved = pd.read_csv(ROOT/'reports/FD001/official_test/predictions.csv')
    merged = after.merge(saved[['engine_id','cycle','LSTM_RUL']], on=['engine_id','cycle'],validate='one_to_one')
    if len(merged) != len(after) or len(after) != 100 or len(saved) != 100:
        raise ValueError('Official endpoint mismatch')
    np.testing.assert_allclose(merged.Predicted_RUL, merged.LSTM_RUL, atol=.001, rtol=0)
    max_diff = float(np.max(np.abs(merged.Predicted_RUL - merged.LSTM_RUL)))
    # Atomic activation only after parity. Original is retained for audit and rollback.
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(target)
    print(f'PASS: {len(history)} recorded sequences exactly equal; {len(after)} endpoint predictions match saved benchmark (max difference {max_diff:.8g} cycles).')
    print(f'Activated {target}; original joblib retained. Remove JSON to roll back.')

if __name__ == '__main__':
    main()
