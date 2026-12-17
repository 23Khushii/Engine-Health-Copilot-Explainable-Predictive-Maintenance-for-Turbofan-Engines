# AERON — Phase 6.7 technical finalization

## Application architecture

React/Vite + TypeScript → FastAPI (one local worker) → frozen FD001 health intelligence. Mission Control, Engine Explorer, Sensor Monitoring, Maintenance Planning, Engineering Copilot, Report Centre and Model Intelligence are active views. The local Dashboard Guide is a separate, curated help system. SQLite stores immutable report snapshots with editable titles; printable reports use browser PDF output. No live aircraft telemetry, multi-user authentication or certified maintenance guidance is supplied.

## Frozen model configuration

- XGBoost F5 (76 features), RUL cap 175, selected refinement trial 31, 1235 trees.
- LSTM S75, 75-cycle sequence, 15 varying sensors, cap 175. Static fusion: 55% XGBoost + 45% LSTM.
- Isolation Forest A3; sustained flag requires five consecutive anomalous observations. U2 empirical RUL intervals, 90% default target, no formal guarantee. H6 condition score, R2 heuristic urgency, P1 conservative review ranking. Refer to individual model cards for evaluation details.
- Official endpoint benchmark is recomputed from `reports/FD001/official_test/predictions.csv` and checked against `model_comparison.csv`. Model Intelligence provides an independent frontend arithmetic check as well. No prediction is substituted when files are missing or inconsistent.

| Model | Overall RMSE | Overall MAE | Critical RMSE (actual RUL ≤25) |
|---|---:|---:|---:|
| XGBoost | 19.612500 | 13.722557 | 5.924667 |
| LSTM | 21.068561 | 14.759810 | 4.697820 |
| Hybrid | 18.572968 | 12.639610 | 4.897013 |

100 official endpoints, 19 critical and 33 with actual RUL ≤50. Hybrid is best overall for RMSE, not best for every scope. Hybrid positive mean bias 7.506 cycles and late prediction rate 65%. Official endpoints were previously evaluated, not independent prospective evidence. Models selected using correlated retrospective development observations. Risk indices are not probabilities; attribution is not causation; health is not a physical percentage. Review allocation is not a maintenance schedule.

## Local verification procedure

From repository root in the Python environment, with both services stopped:

1. `python -m pytest tests/ -q` (1379 tests collected from patched source; full local run required).
2. `python -m src.preprocessing.migrate_lstm_scaler` — one-time optional migration. Uses trusted original joblib, existing LSTM checkpoint, raw FD001 test histories and saved official predictions. All sequence inputs and keys must be exactly equal; endpoint predictions must match within 0.001 cycles. Only then writes `models/FD001/final_lstm/preprocessing.json` atomically. Original joblib retained and hashed. If migration fails, no JSON activation. Rollback: remove the JSON sidecar while services are stopped. No retraining. JSON and original joblib must both remain available. The version warning may occur during migration; future reads of the matching JSON bypass unpickling. Do not use untrusted artifacts.
3. `python -m src.copilot.ingestion` — regenerate boundary-aware chunks and provenance. Chroma automatically uses a new content fingerprint if chunks changed. Keep old collection if rollback needed.
4. Start Ollama (embeddings required); `python -m src.copilot.retrieval_evaluation` to measure source retrieval. Optional `AERON_LLM_EVIDENCE=1` for Qwen3 constrained evidence selection.
5. Start FastAPI at 127.0.0.1:8000. In a separate terminal, run `python -m src.copilot.evaluation.phase67`. 100 scripted prompts, with numerical checks using saved endpoints (0.001-cycle tolerance), distinct session groups, unsupported/guardrail and source-match checks. Report written to `reports/FD001/copilot/phase67_live.json`. Nonzero exit indicates a failure or incomplete execution. A source match is not semantic entailment. Qwen3 is optional and free-form generative RAG, streaming and durable engineering chat are not implemented.
6. In frontend, `npm test`, `npm run build`, `npm run dev`. Check Model Intelligence all three scopes, all three models, inspect a point, benchmark report shortcut and Dashboard Guide navigation. Recheck the remaining modules. Run `python -m src.api.report_smoke` against active API to exercise report management. Verify local SQLite persistence across restarts.

## Remaining deployment work

Raw data and trained artifacts are excluded from Git. A fresh clone is not yet self-contained. Phase 7 must provide documented trusted artifact acquisition/reproduction, lock dependencies, Docker persistence, CI test separation, and portfolio documentation. Local system remains a simulated-data research demonstrator, not for operational use.
