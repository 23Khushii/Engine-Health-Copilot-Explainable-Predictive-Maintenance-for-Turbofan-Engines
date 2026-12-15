# SHAP explainability development report

## Objective and implementation

Explain the frozen FD001 XGBoost model and reconcile its contribution to the fixed hybrid model. No retraining or official-test tuning. SHAP 0.48.0 with tree-path-dependent TreeExplainer and raw model output. Reuse XGBoostInferenceEngine.transform_input; batch size 128. Verify raw output against inference and reconstructed output with absolute tolerance 0.001 and relative tolerance 1e-5.

## Analysis protocol

100 final-cycle training observations; 500 observations at floor(20%, 40%, 60%, 80%, 100% of recorded lifetime), one per engine per stage; 192 cycles for engine 1; 100 final-cycle hybrid reconciliations. Lifetime fractions select retrospective prefixes only, not model inputs. Global rankings use the 500 stage observations.

## Results

| Scope | Maximum absolute reconstruction error (cycles) | Clipped rows |
|---|---:|---:|
| Latest | 0.0000778872 | 3 |
| Stages | 0.0005922004 | 6 |
| Temporal | 0.0003727479 | 1 |
| Hybrid | 0.0000428380 | — |

Raw baseline: 100.73098755 cycles. Weighted baseline: 55.40204315 cycles.

Top individual features: cycle_scaled (12.730913), sensor_4_rolling_mean (11.242816), sensor_11_initial_deviation (5.324659), sensor_15_rolling_mean (3.619765), sensor_3_rolling_mean (3.571657). Leading sensor groups: sensor_4 (12.294992), sensor_11 (6.781232), sensor_15 (4.788271). Values are mean absolute SHAP in cycles; group values are absolute net signed contributions averaged across observations.

## Reproduction

```powershell
python -m pytest tests/test_shap_engine.py -v
python -m src.explainability.explainability_report
python -m pytest tests/ -q
```

Reports: `reports/FD001/explainability/` (11 CSVs and five PNGs). Saved CSV audit checked keys, dimensions, finite latest/stage values, clipping, signed aggregation, global rankings and weighted reconciliation. No independent inference rerun was performed during archive audit. Local regression: 1088 passed, 33 warnings.

## Limitations

Training-stage descriptive attribution, not held-out performance or physical causality. Correlated features and signed cancellation affect rankings. LSTM output is not feature attribution. Hybrid weights are hardcoded and must remain synchronized. Temporal CSV stores grouped rather than individual contributions. The LSTM scaler cross-version warning remains unresolved.
