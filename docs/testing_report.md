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

Tests cover synthetic training, schema rejection, engine separation, causal prefix invariance, scaler immutability, artifact integrity, prediction bounds and numerical metrics. Full training reproduction was verified separately in a local execution. Automated coverage is incomplete, particularly for orchestration and baseline modules; passing tests do not establish absence of defects. No official test model evaluation has been performed.

```bash
python -m pytest tests/ -q --cov=src --cov-report=term-missing
```
