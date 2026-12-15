"""Fold-local sensor scaling and causal, right-padded sequences."""
from dataclasses import dataclass
from numbers import Integral
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SENSORS = tuple(f"sensor_{i}" for i in range(1, 22))
KEYS = ["engine_id", "cycle"]


def validate_history(df):
    if not isinstance(df, pd.DataFrame) or df.empty or df.columns.has_duplicates:
        raise ValueError("Expected nonempty history with unique columns")
    cols = KEYS + list(SENSORS)
    if not set(cols).issubset(df.columns):
        raise ValueError("Missing history columns")
    for col in cols:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]) or pd.api.types.is_complex_dtype(df[col]):
            raise ValueError(f"Invalid numeric column: {col}")
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite history")
    for col in KEYS:
        if not pd.api.types.is_integer_dtype(df[col]) or (df[col] <= 0).any() or (df[col] > np.iinfo(np.int64).max).any():
            raise ValueError("Keys must be positive int64-compatible integers")
    if df.duplicated(KEYS).any():
        raise ValueError("Duplicate history keys")
    out = df.sort_values(KEYS).reset_index(drop=True)
    for _, group in out.groupby("engine_id", sort=False):
        if not np.array_equal(group.cycle.to_numpy(), np.arange(1, len(group)+1)):
            raise ValueError("Histories must start at cycle 1 and be contiguous")
    return out


@dataclass
class SequenceBatch:
    inputs: np.ndarray
    lengths: np.ndarray
    keys: pd.DataFrame
    actual_rul: np.ndarray | None = None
    targets: np.ndarray | None = None


class SequencePipeline:
    def __init__(self, sequence_length=30, rul_cap=175, feature_mode="F0"):
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, Integral) or sequence_length < 1:
            raise ValueError("Invalid sequence length")
        if rul_cap is not None and (isinstance(rul_cap, bool) or not isinstance(rul_cap, Integral) or rul_cap < 1):
            raise ValueError("Invalid RUL cap")
        self.sequence_length = int(sequence_length)
        self.rul_cap = rul_cap
        if feature_mode not in ("F0", "F1", "F2", "F3"):
            raise ValueError("Invalid feature mode")
        self.feature_mode = feature_mode
        self.sensors = None
        self.scaler = None

    def _feature_frame(self, history):
        mode = getattr(self, "feature_mode", "F0")
        features = history[self.sensors].copy()

        if mode in ("F2", "F3"):
            initial = history.groupby(
                "engine_id", sort=False
            )[self.sensors].transform("first")

            deviations = history[self.sensors] - initial

            deviations.columns = [
                f"{sensor}_initial_deviation"
                for sensor in self.sensors
            ]

            features = pd.concat(
                [features, deviations], axis=1
            )

        if mode in ("F1", "F3"):
            features["engine_age"] = history["cycle"]

        return features

    def fit(self, train):
        train = validate_history(train)
        sensors = [s for s in SENSORS if train[s].nunique() > 1]
        if not sensors:
            raise ValueError("No varying sensors")
        self.sensors = sensors
        features = self._feature_frame(train)
        self.feature_columns = features.columns.tolist()
        self.scaler = StandardScaler().fit(features)
        return self

    def transform(self, history, points=None, *, complete_lifetimes=False):
        """Labels only when caller certifies complete run-to-failure histories.

        points selects observed engine/cycle pairs; it never supplies features.
        """
        if self.scaler is None:
            raise RuntimeError("Fit pipeline first")
        history = validate_history(history)
        if points is None:
            keys = history[KEYS].copy()
        else:
            if not isinstance(points, pd.DataFrame) or not set(KEYS).issubset(points.columns) or points.empty:
                raise ValueError("Invalid evaluation points")
            keys = points[KEYS].copy()
            for col in KEYS:
                if not pd.api.types.is_integer_dtype(keys[col]) or keys[col].isna().any() or (keys[col] <= 0).any():
                    raise ValueError("Invalid point keys")
            if keys.duplicated().any():
                raise ValueError("Duplicate evaluation points")
            keys = keys.sort_values(KEYS).reset_index(drop=True)
        values = self.scaler.transform(self._feature_frame(history)).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scaled features")
        lookup = {(int(e), int(c)): i for i, (e,c) in enumerate(history[KEYS].itertuples(index=False, name=None))}
        x = np.zeros((len(keys), self.sequence_length, values.shape[1]), dtype=np.float32)
        lengths = np.empty(len(keys), dtype=np.int64)
        for j, (e,c) in enumerate(keys.itertuples(index=False, name=None)):
            if (e,c) not in lookup:
                raise ValueError("Point missing from history")
            end = lookup[e,c] + 1
            length = min(int(c), self.sequence_length)
            x[j,:length] = values[end-length:end]
            lengths[j] = length
        actual = targets = None
        if complete_lifetimes:
            lifetime = history.groupby("engine_id").cycle.max()
            actual = (keys.engine_id.map(lifetime) - keys.cycle).to_numpy(dtype=np.float32)
            targets = actual.copy() if self.rul_cap is None else np.minimum(actual, self.rul_cap)
        return SequenceBatch(x, lengths, keys, actual, targets)
