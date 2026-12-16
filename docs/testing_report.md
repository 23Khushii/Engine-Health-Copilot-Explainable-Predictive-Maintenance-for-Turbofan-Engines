# Testing and verification report

Recorded local regression run: 15 December 2026, Windows, Python 3.10.9.

| Metric | Result |
|---|---:|
| Passing tests | 1035 |
| Failures | 0 |
| Warnings | 31 |
| Statement coverage | 57% |
| Covered statements | 2315 / 4091 |
| Runtime | 63.99 seconds |

The warnings concern Optuna's experimental multivariate sampler. An intermittent Tkinter plotting error was addressed by selecting the noninteractive Agg backend in test configuration; subsequent verification tests and the full regression passed.

| Module | Coverage |
|---|---:|
| Advanced features | 95% |
| Advanced pipeline | 73% |
| Metrics | 81% |
| Optuna optimizer / objective | 84% / 82% |
| Final XGBoost | 65% |
| Inference | 74% |
| Verification | 57% |
| Weighted XGBoost | 73% |
| Original XGBoost | 50% |
| RUL target experiment | 46% |
| Feature experiment | 17% |
| Weighting experiment | 23% |
| Baselines / linear regression / validation | 0% |

Tests cover synthetic training, schema rejection, engine separation, causal prefix invariance, scaler immutability, artifact integrity, prediction bounds and numerical metrics. Full training reproduction was verified separately in a local execution. Automated coverage is incomplete, particularly for orchestration and baseline modules; passing tests do not establish absence of defects. At the time of this earlier run, official test evaluation was pending.

```bash
python -m pytest tests/ -q --cov=src --cov-report=term-missing
```

## Phase 2 final regression — 15 December 2026

Windows, Python 3.10.9, PyTorch 2.14.1+cpu, scikit-learn 1.7.2, XGBoost 2.1.4.

- 1071 passed, 0 failed, 33 warnings, 57.72 seconds.
- Dedicated inference suite: 11 passed in 8 seconds.
- 31 Optuna experimental warnings; 2 scaler version warnings (1.6.1 to 1.7.2).
- Coverage above is historical; no new coverage measurement was supplied.

Official test predictions reproduced locally for 100 engines with absolute tolerance 0.001 cycles and zero relative tolerance.

| Model | Maximum absolute difference (cycles) |
|---|---:|
| XGBoost | 1.421085e-14 |
| LSTM | 2.010254e-05 |
| Hybrid | 7.629395e-06 |

Run `python -m scripts.verify_local_predictions` and `python -m pytest tests/ -q`. Artifact-dependent tests require the local dataset and trained artifacts. Passing this benchmark does not establish general cross-version compatibility or absence of defects.

## Phase 3.1 regression — 15 December 2026

1085 passed, zero failures, 33 warnings, 53.02 seconds. Eleven anomaly experiment tests and three inference tests added. Artifact round-trip passed. Existing warnings: 31 Optuna experimental and two LSTM scaler cross-version warnings. Coverage not remeasured. Report audit verified saved scores and persistence flags, not independent model refitting.

## Phase 3.2 regression — 16 December 2026

Windows, Python 3.10.9, SHAP 0.48.0, NumPy 2.2.6, XGBoost 2.1.4. Local run: 1088 passed, zero failures, 33 warnings, 56.44 seconds. Dedicated SHAP tests: 3 passed in 12.89 seconds (sensor aggregation, clipping reconciliation, prefix invariance). No core dependency versions changed; pip check passed. Coverage not remeasured. Existing warnings: 31 Optuna experimental and two LSTM scaler version warnings.

Saved report audit independently recomputed feature and sensor importance, clipping and reconstruction from CSV values; it did not rerun model inference. Maximum reconstruction errors (cycles): latest 0.0000778872, stages 0.0005922004, temporal 0.0003727479, hybrid 0.0000428380.

## Uncertainty
User regression: 1094 passed, 33 existing warnings, 63.69 s. Saved interval audit: 4800 rows and 48 summaries reproduced. Four new inference tests supplied; full local regression pending.

## Health scoring

Initial local regression: 1,106 passed, 33 existing warnings. Refined scoring tests: 14 passed in isolated execution; full local regression pending (expected 1,112).

## Failure risk
Initial local regression: 1118 passed, 33 existing warnings, 60.54 s. Final regression pending.

## Fleet prioritization
Prior local failure-risk regression: 1122 passed, 33 warnings, 58.72 s. Fleet isolated tests: 9 passed. Development and official saved-report evaluation reproduced in packaging environment; live inference and full local regression pending (expected 1131 tests).

## Unified intelligence

Isolated orchestration tests: 11 passed using injected inference. Previous local fleet regression: 1131 passed, 33 warnings, 46.74 s. Live model parity, SHAP integration and full regression pending.
