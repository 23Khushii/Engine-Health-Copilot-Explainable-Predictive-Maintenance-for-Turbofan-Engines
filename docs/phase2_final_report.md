# Phase 2 final report

## Methodology

FD001 simulated turbofan data: 100 training engines, 20,631 observations; 100 test engines, 13,096 observations. Statistical and linear baselines preceded XGBoost. Engine-level CV used 80 development engines and 400 retrospective cutoff points; inner engine splits controlled early stopping. Target caps, causal features, Optuna refinement and degradation weighting were compared. F5 cap175 trial31 with no weighting was selected; final XGBoost refit used 1235 trees. See [XGBoost development](xgboost_development.md).

LSTM experiments compared 18 configurations across sequence lengths, architecture and feature modes. S75 selected for balanced performance; final refit used median 10 epochs. See [LSTM development](lstm_development.md). Static and adaptive fusion were explored on aligned development predictions; frozen 55:45 static fusion selected for simplicity and balanced accuracy. Both final models trained on all 100 training engines before official test evaluation.

## Official test results

| Model | RMSE | MAE | R² | NASA score | Critical RMSE (RUL ≤ 25) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 19.612500 | 13.722557 | 0.777256 | 1788.386830 | 5.924667 |
| LSTM | 21.068561 | 14.759810 | 0.742954 | 3437.655615 | 4.697820 |
| Hybrid | 18.572968 | 12.639610 | 0.800243 | 1420.194715 | 4.897013 |

Hybrid RMSE is 5.30% lower than XGBoost and 11.84% lower than LSTM; NASA score is 20.59% lower than XGBoost. LSTM has the lowest critical RMSE. Hybrid near-failure RMSE (RUL ≤ 50) is 5.761901, versus 6.011414 XGBoost and 7.320385 LSTM. No test-driven retuning was performed.

## Verification and next steps

1071 tests passed; local CPU predictions reproduced Colab within 0.001 cycles. See [testing report](testing_report.md). Unified inference is implemented. Anomaly detection, SHAP, uncertainty calibration, health scoring and maintenance prioritization remain Phase 3 work.

## Limitations

The hybrid has positive mean error of 7.506 cycles and a 65% late-prediction rate. Critical results use only 19 engines; near-failure results use 33. Development selection reused 400 correlated retrospective points from 80 engines; it is not an independent estimate. Only FD001 has been evaluated. Cross-version scikit-learn deserialization reproduced the benchmark but is unsupported in general. This is a simulated-data research prototype, not a certified aviation maintenance system.
