# Explainability model card

## Intended use

Research and portfolio interpretation of FD001 RUL predictions. Not certified maintenance guidance or fault diagnosis.

## Method

TreeSHAP, SHAP 0.48.0, tree-path-dependent reference, raw XGBoost output, 76 engineered features. Baseline plus signed feature contributions reconstructs raw RUL; clipping adjustment reconciles to [0,175]. Group contributions sum by sensor ID, retaining engine age separately. Hybrid output = 0.55 × (baseline + feature contributions + clipping adjustment) + 0.45 × LSTM output.

## Interface

`ShapEngine.explain(history, latest=True, batch_size=128)` returns summary, engineered features and contributions. Supply contiguous raw engine histories starting at cycle 1. `aggregate_sensors(values)` and `global_importance(values)` provide grouped and global results. `reconcile(summary, values, hybrid)` returns reconciliation and weighted contributions.

## Verification

Three dedicated tests passed; full local suite 1088 passed. Saved stage maximum raw reconstruction error 0.0005922 cycles; hybrid maximum 0.00004284 cycles. These measure arithmetic fidelity, not RUL prediction accuracy.

## Constraints

Requires trusted local trained artifacts and matching preprocessing. Explanations describe model behaviour; no physical causal claims, no LSTM sensor attributions, no calibrated uncertainty. Global rankings use training histories. Grouping can cancel opposing contributions. Hardcoded ensemble weights must be updated if fusion changes. Existing LSTM scaler version mismatch requires resolution before deployment.
