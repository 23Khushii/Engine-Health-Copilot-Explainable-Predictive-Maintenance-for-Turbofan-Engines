# XGBoost development methodology

## Data and protocol
FD001 contains 100 training engines and 20,631 observations. The initial split uses 80 development and 20 validation engines (seed 42). Subsequent five-fold development CV uses 64 outer-training and 16 outer-evaluation engines per fold. Inner engine splits select tree counts; preprocessing is fitted independently within each training partition. Evaluation uses up to five retrospective lifetime-fraction cutoffs (15%, 30%, 50%, 70%, 90%), minimum 30 observed cycles, yielding 400 points across 80 engines. Lifetime fractions are evaluation-only, not model inputs. Points from the same engine are correlated.

## Experiments
- Statistical, age-based and linear/ridge baselines; initial XGBoost uses 61 features and cap 125.
- Target-cap study compares 100, 125, 150, 175, 200 and uncapped targets. Cap 175 improves pooled RMSE from 41.9137 to 36.6755 cycles under development CV.
- Nine feature configurations compare rolling windows, EMA, differences, slopes, initial deviation and min/max features. F5 adds initial sensor deviation to the original features, yielding 76 features and RMSE 32.7873 at cap 175.
- Optuna TPE search and refinement use engine-group CV, inner early stopping, SQLite persistence and fold-level pruning. Refinement imports 11 compatible historical trials; imported trials are not independent new fits.
- Weighting experiment compares three base configurations and five degradation-aware weight policies. Weighted variants did not improve critical RMSE relative to their matched unweighted references; W0 was retained.

## Selection
| Candidate | RMSE | MAE | Mean NASA score | Critical RMSE |
|---|---:|---:|---:|---:|
| F5 reference | 32.7873 | 21.1163 | 1578.0622 | 5.4439 |
| Refinement 29 | 32.2273 | 20.8880 | 1473.0061 | 6.1664 |
| Refinement 31 | 32.3565 | 20.7661 | 1831.9123 | 5.4805 |

Trial 31 was selected as an engineering tradeoff: lower MAE and critical RMSE than trial 29, at the cost of higher overall RMSE and NASA score. It is not the best candidate on every metric. Critical means actual RUL <=25 cycles. NASA score is asymmetric and sensitive to large errors.

## Final fit and verification
Median of fold tree counts (1534, 922, 1088, 2135, 1235) is 1235. Refit preprocessing and XGBoost on all 100 training engines with no early stopping or sample weighting. Seven numerical reproduction checks matched exactly in the recorded local run. SHA-256 checks cover the model, scaler and preprocessing configuration.

## Reproduction workflow
After the README preprocessing and experiment commands, the original search used `python -m src.models.optuna_runner --stage pilot --trials 5` followed by `--stage initial --trials 30`. Refinement uses `configs/xgboost_refinement.yaml`; a reference trial, compatible warmstart imports and 20 new trials were run. The original search had duplicate configurations across resumed sessions; the session sampler was subsequently adjusted. See `src/models/optuna_warmstart.py` for its CLI and import options. Run `python -m src.models.weighting_experiment` with the required local studies. Final training (`python -m src.models.final_xgboost`) requires the exact selected study, trial and fold artifacts; `python -m src.models.xgboost_inference` and `python -m src.models.xgboost_verification` verify the resulting artifacts. A fresh stochastic search is not guaranteed to recreate the historical trial IDs or exact database. The ignored local databases must be retained separately for exact reproduction.

## Limitations
Development CV was reused for selection and is optimistic as an independent estimate. Official test model evaluation remains pending. The earlier 20 validation engines are not a pristine holdout after prior use and final refit. FD002–FD004 generalization, uncertainty and robustness remain unvalidated.
