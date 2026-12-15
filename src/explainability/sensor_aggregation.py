"""Signed aggregation preserves additivity; magnitude ranks influence."""
import re
import numpy as np
import pandas as pd

def aggregate_sensors(values):
    groups = {}
    for name in values.columns:
        match = re.match(r'^sensor_(\d+)(?:_|$)', name)
        group = 'sensor_'+match.group(1) if match else name
        groups.setdefault(group, []).append(name)
    result = pd.DataFrame({g:values[cols].sum(axis=1) for g,cols in groups.items()}, index=values.index)
    np.testing.assert_allclose(result.sum(axis=1), values.sum(axis=1), atol=1e-9)
    return result

def global_importance(values):
    return pd.DataFrame({'Feature':values.columns,'Mean_Absolute_SHAP':values.abs().mean().to_numpy(),'Mean_Signed_SHAP':values.mean().to_numpy()}).sort_values('Mean_Absolute_SHAP', ascending=False)
