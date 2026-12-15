# Health scoring model card

Default H6: min(R, 0.5 R + 0.3 A + 0.2 U), where R and U are point RUL and 90% lower bound divided by 175 and multiplied by 100; A is threshold-relative anomaly health. Categories use 20-point bins. Use `HealthInferenceEngine().predict_latest(history)`. The score is an experimental index, not physical health, failure probability or certified maintenance advice. RUL and its lower bound are dependent; anomaly penalties can be weak and the intervals lack formal coverage guarantees.
