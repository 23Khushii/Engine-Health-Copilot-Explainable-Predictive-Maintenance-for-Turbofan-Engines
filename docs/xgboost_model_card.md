# Model card: FD001 XGBoost v1.0.0

**Status:** trained and locally verified research prototype. Not certified for aviation maintenance or safety-critical decisions.

| Property | Value |
|---|---|
| Selected configuration | Refinement trial 31 / B2_W0 |
| Feature configuration | F5, 76 features |
| Training engines / rows | 100 / 20,631 |
| Target | RUL capped at 175 cycles |
| Prediction bounds | 0–175 cycles |
| Trees | 1,235 |
| Weighting | W0 (unweighted) |
| Runtime | XGBoost 2.1.4, CPU |

Exact hyperparameters are in `configs/xgboost_final.yaml`. Inputs are the 26 canonical FD001 columns with contiguous observed engine histories starting at cycle 1. The model uses causal features, including initial sensor deviation. The output is estimated RUL in cycles, not a calibrated probability of failure.

## Development performance
80 engines, 400 retrospective evaluation points: RMSE 32.3565, MAE 20.7661, mean NASA score 1831.9123, critical RMSE 5.4805 and critical MAE 3.9624 cycles. These are selection-stage cross-validation results, not performance of the final refit on an independent test set. Critical late prediction rate was 71.64%; overprediction near failure remains a concern.

## Local verification
Seven reproduction comparisons matched exactly. Recorded median end-to-end latency was 85.32 ms for a 100-cycle single-engine history and 225.63 ms for ten engines with 100 cycles each. Median repeated model load was 560.79 ms. These are local CPU measurements, not deployment guarantees.

## Limitations and intended use
Simulated FD001 only; no real-world or multi-condition validation. Capping limits predictions for long remaining lifetimes. Full observed history is required; missing-history inference is unsupported. No calibrated uncertainty or safety guarantee. Use only for research, education and portfolio demonstration. Load joblib artifacts only from trusted sources. Official test evaluation and LSTM comparison are pending.
