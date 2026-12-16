"""Observed FD001 sensor data only; no labels, extrapolation or inference."""
import numpy as np
from .errors import RequestError

CHANNELS = [f'sensor_{i}' for i in range(1, 22)]


def sensor_history(history, engine_id):
    columns = ['engine_id', 'cycle', *CHANNELS]
    if not set(columns).issubset(history.columns):
        raise ValueError('Sensor history is missing canonical columns')
    rows = history.loc[history.engine_id == engine_id, columns].sort_values('cycle')
    if rows.empty:
        raise RequestError(404, 'Engine not found in FD001 test histories')
    values = rows[CHANNELS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.array_equal(rows.cycle.to_numpy(), np.arange(1, len(rows)+1)):
        raise ValueError('Invalid observed sensor history')
    return {'dataset': 'FD001', 'split': 'test', 'research_only': True,
            'engine_id': int(engine_id), 'observations': len(rows),
            'channels': CHANNELS.copy(),
            'history': [{'cycle': i+1, **dict(zip(CHANNELS, map(float, row)))} for i, row in enumerate(values)]}
