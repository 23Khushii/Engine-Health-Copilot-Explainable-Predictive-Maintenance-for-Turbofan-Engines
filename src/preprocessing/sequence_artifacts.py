"""Persist trusted fitted sequence pipelines."""
from pathlib import Path
import joblib
from .sequence_pipeline import SequencePipeline

def save_pipeline(pipeline, path):
    if not isinstance(pipeline, SequencePipeline) or pipeline.scaler is None:
        raise ValueError('Fitted pipeline required')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    joblib.dump(pipeline, tmp); tmp.replace(path)

def load_pipeline(path):
    path = Path(path)
    portable = path.with_suffix('.json')
    if portable.exists():
        from .portable_sequence import load_portable
        return load_portable(portable, path)
    pipeline = joblib.load(path)  # trusted local artifacts only
    if not isinstance(pipeline, SequencePipeline) or pipeline.scaler is None:
        raise ValueError('Invalid pipeline artifact')
    return pipeline
