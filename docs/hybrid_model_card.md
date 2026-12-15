# Hybrid model card

Frozen static fusion: 0.55 × XGBoost + 0.45 × LSTM. XGBoost uses F5, cap 175, refinement trial 31, unweighted training and 1235 trees; LSTM uses S75. Both predictions are clipped to [0,175]. Selection used development CV only: 211 candidate rows including repeated endpoints and standalone models. The selected balance is not the minimum of every metric. Development RMSE 31.521083, MAE 20.017462, critical RMSE 3.950319.

## Official test

| Model | RMSE | MAE | R² | NASA score | Critical RMSE (RUL ≤ 25) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 19.612500 | 13.722557 | 0.777256 | 1788.386830 | 5.924667 |
| LSTM | 21.068561 | 14.759810 | 0.742954 | 3437.655615 | 4.697820 |
| Hybrid | 18.572968 | 12.639610 | 0.800243 | 1420.194715 | 4.897013 |

```python
from src.models.hybrid_inference import HybridInferenceEngine
from src.preprocessing.data_loader import load_dataset

engine = HybridInferenceEngine()
history = load_dataset("FD001", "test")
print(engine.predict_latest(history))
```

Requires trusted local final model artifacts under `models/FD001/final_xgboost/` and `models/FD001/final_lstm/`, and `configs/hybrid_final.yaml`. Artifacts are not included in Git; a fresh clone alone cannot run inference. Use complete observed histories starting at cycle 1 with the original raw schema. `predict` returns historical predictions; `predict_latest` returns one row per engine; `predict_engine(history, engine_id)` returns the latest prediction for a selected engine. `Model_Disagreement` is an absolute difference, not calibrated uncertainty.

The hybrid has positive mean error of 7.506 cycles and a 65% late-prediction rate. Critical results use only 19 engines; near-failure results use 33. Development selection reused 400 correlated retrospective points from 80 engines; it is not an independent estimate. Only FD001 has been evaluated. Cross-version scikit-learn deserialization reproduced the benchmark but is unsupported in general. This is a simulated-data research prototype, not a certified aviation maintenance system.
