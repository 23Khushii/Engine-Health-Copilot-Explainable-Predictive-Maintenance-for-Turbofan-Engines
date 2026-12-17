"""Version-independent, inference-only representation of a fitted sequence scaler."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .sequence_pipeline import SequencePipeline, SENSORS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FrozenScaler:
    def __init__(self, names, mean, scale):
        self.feature_names_in_ = np.asarray(names, dtype=object)
        self.n_features_in_ = len(names)
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)
        if (self.mean_.shape != (len(names),) or self.scale_.shape != (len(names),)
                or not np.isfinite(self.mean_).all() or not np.isfinite(self.scale_).all()
                or (self.scale_ <= 0).any()):
            raise ValueError('Invalid frozen scaling parameters')

    def transform(self, frame):
        if list(frame.columns) != list(self.feature_names_in_):
            raise ValueError('Frozen scaler feature order mismatch')
        values = frame.to_numpy(dtype=np.float64, copy=True)
        values -= self.mean_
        values /= self.scale_
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite scaled data')
        return values


def payload(pipeline, original):
    scaler = pipeline.scaler
    if not scaler.with_mean or not scaler.with_std:
        raise ValueError('Only centered and scaled StandardScaler is supported')
    if list(scaler.feature_names_in_) != pipeline.feature_columns:
        raise ValueError('Feature order mismatch')
    return {'version': 1, 'source_sha256': sha256(original), 'sequence_length': pipeline.sequence_length,
            'rul_cap': pipeline.rul_cap, 'feature_mode': pipeline.feature_mode,
            'sensors': list(pipeline.sensors), 'feature_columns': list(pipeline.feature_columns),
            'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}


def restore(data, original):
    if data['version'] != 1 or data['source_sha256'] != sha256(original):
        raise ValueError('Portable scaler does not match original trusted artifact')
    sensors = data['sensors']
    if not isinstance(sensors, list) or not sensors or sensors != [s for s in SENSORS if s in sensors]:
        raise ValueError('Invalid portable sensor selection')
    p = SequencePipeline(data['sequence_length'], data['rul_cap'], data['feature_mode'])
    expected = sensors.copy()
    if p.feature_mode in ('F2', 'F3'):
        expected += [f'{s}_initial_deviation' for s in sensors]
    if p.feature_mode in ('F1', 'F3'):
        expected += ['engine_age']
    if data['feature_columns'] != expected:
        raise ValueError('Invalid portable feature layout')
    p.sensors = sensors
    p.feature_columns = expected
    p.scaler = FrozenScaler(expected, data['mean'], data['scale'])
    return p


def load_portable(path, original):
    return restore(json.loads(Path(path).read_text(encoding='utf-8')), original)
