"""Proxy evaluation, not labeled fault detection accuracy."""
import numpy as np
from scipy.stats import spearmanr

def evaluate(scores, threshold):
    d = scores.copy()
    d["RUL"] = d.groupby("engine_id").cycle.transform("max") - d.cycle
    early = d.loc[d.cycle <= 20]
    late = d.loc[d.RUL <= 25]
    if early.empty or late.empty:
        raise ValueError("Missing evaluation stage")
    correlations = []
    for _, g in d.groupby("engine_id"):
        if g.Anomaly_Score.nunique() > 1 and len(g)>1:
            correlations.append(float(spearmanr(g.cycle,g.Anomaly_Score).statistic))
    early_rate = (early.Anomaly_Score > threshold).groupby(early.engine_id).mean().mean()
    late_rate = (late.Anomaly_Score > threshold).groupby(late.engine_id).mean().mean()
    return dict(Early_Alert_Rate=float(early_rate), Late_Alert_Rate=float(late_rate), Separation=float(late_rate-early_rate), Mean_Progression=float(np.mean(correlations)) if correlations else 0.0)
