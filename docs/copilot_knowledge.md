# Copilot engineering knowledge

The FD001 unified intelligence engine uses a 55% XGBoost and 45% LSTM hybrid RUL estimate in cycles. U2 empirical intervals target 90% coverage by default, without formal guarantees. H6 is the health configuration, R2 is the heuristic multi-horizon risk method, and P1 ranks by conservative lower RUL bound. Risk scores are not probabilities. Fleet rank is relative to the supplied fleet, not an optimized maintenance schedule.

SHAP attributes XGBoost model output to features, not physical failure causes. The hybrid explanation includes weighted LSTM output, not LSTM feature attribution. The system is a research prototype, not certified aviation maintenance guidance. No calendar failure date can be inferred from cycle predictions alone.

Live engine values must come from the intelligence tools. Saved fleet reports are benchmark snapshots, not live telemetry. Do not infer missing facts or interpret uncertainty bounds as guarantees.
