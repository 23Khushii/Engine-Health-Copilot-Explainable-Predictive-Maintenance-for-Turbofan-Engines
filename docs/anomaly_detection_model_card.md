# Isolation Forest model card

## Intended use
Research and portfolio demonstration of departure from early-life reference behavior on simulated FD001 turbofan histories. Not certified for maintenance decisions, not a fault classifier or calibrated failure probability.

## Final configuration
A3, 15 selected sensors, 60 features (raw, rolling mean, rolling standard deviation, initial deviation), rolling window 10, reference first 20 cycles, 200 trees, seed 42, 99th percentile, five consecutive anomalous cycles. Final fit uses 2,000 reference observations from 100 training engines (20,631 total observations). Threshold 0.5222348596232588. scikit-learn 1.7.2.

## Artifacts
`models/FD001/final_anomaly/anomaly_model.joblib` and `model_metadata.json`. Recorded model SHA-256 `eb3e366f1b9c3933338bd7112c0f19248cb2c0c8668c2059d5ba37dbf542714e`. Model binary not included in repository. Load only trusted local artifacts with matching versions. Local serialization round-trip passed; binary hash was reported by training, not independently verified from this report archive.

## Inference
```python
from src.anomaly_detection.anomaly_inference import AnomalyInferenceEngine
from src.preprocessing.data_loader import load_dataset
engine = AnomalyInferenceEngine()
print(engine.predict_latest(load_dataset('FD001', 'train')).head())
```
Use complete contiguous observed histories starting at cycle 1. Higher score indicates greater departure; `Is_Anomalous` is a point alert, `Persistent_Alert` requires five consecutive anomalous cycles. No future observations or RUL labels are needed at inference.

## Evaluation and limitations
Development P5: 0/80 early-life engines alerted, 80/80 late-life engines alerted, late observation alert rate 99.8558%, median first-alert RUL 45.5 cycles. No explicit anomaly labels, no independent calibration, no official test anomaly evaluation yet. FD001 only; operating regime shifts and sensor faults may affect scores. First alert is not verified fault onset. Final training endpoints all alert (in-sample). Selection on the same development folds may be optimistic. Full local regression: 1085 passed, 33 warnings, 53.02 seconds. Existing LSTM scaler version warnings remain unresolved.
