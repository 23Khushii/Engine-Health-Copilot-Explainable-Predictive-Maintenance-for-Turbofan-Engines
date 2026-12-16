# Unified health intelligence

`HealthIntelligenceEngine` lazily initializes and reuses the existing R2 inference chain (H6, U2 at 90%, hybrid and anomaly). Fleet assessment invokes that chain once, then uses P1 ranking and optional capacity allocation. Individual assessments have no fleet-relative rank. Temporal assessments return all observed cycles. SHAP is lazy and reconciles XGBoost contributions with the hybrid output; it loads its own XGBoost instance and performs additional inference for verification. Separate calls recompute predictions; there is no cross-request cache or concurrency guarantee.

The interface returns pandas frames for fleet/history, dictionaries for individual assessments and explanations, and strict JSON-compatible report dictionaries. Model info describes frozen configuration, not artifact provenance. Reports are research-only: risk scores are not probabilities, intervals lack formal coverage guarantees, and ranking is not an operational maintenance schedule. Urgent unselected engines are counted independently of capacity.

Run `python -m src.intelligence.benchmark` with local model artifacts and data. Cold/warm timings are descriptive, not a performance guarantee. Dedicated tests use injected fake inference and do not establish model parity. Live parity and full regression remain required. Existing scaler compatibility warning remains unresolved.
