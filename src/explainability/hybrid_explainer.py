"""Partial hybrid attribution, not LSTM feature attribution."""
import numpy as np
import pandas as pd
from .shap_engine import KEYS

def reconcile(summary, values, hybrid):
    hybrid = hybrid.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(summary[KEYS].reset_index(drop=True), hybrid[KEYS], check_dtype=False)
    np.testing.assert_allclose(summary.Predicted_RUL, hybrid.XGBoost_RUL, atol=.001, rtol=1e-5)
    weighted = values*.55
    result = summary[KEYS].copy()
    result['Weighted_XGB_Baseline'] = .55*summary.Base_RUL
    result['Weighted_XGB_Clipping'] = .55*summary.Clipping_Adjustment
    result['Weighted_LSTM_Output'] = .45*hybrid.LSTM_RUL
    result['Hybrid_RUL'] = hybrid.Ensemble_RUL
    result['Reconstructed_Hybrid'] = result.Weighted_XGB_Baseline+weighted.sum(axis=1)+result.Weighted_XGB_Clipping+result.Weighted_LSTM_Output
    np.testing.assert_allclose(result.Reconstructed_Hybrid,result.Hybrid_RUL,atol=.001,rtol=1e-5)
    return result, weighted
