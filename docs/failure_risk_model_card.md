# Failure risk model card
## Failure risk assessment (FD001)

R2 is frozen from development comparison: interval ramp with bounded anomaly boost, horizons 10/25/50 cycles, alert threshold 50. Categories use cutoffs 20/40/60/80; Moderate spans the alert threshold. Scores are heuristic urgency indices, not probabilities. Zero does not establish absence of risk. R4 remains exploratory. Development has no positive 10-cycle events. Official benchmark uses previously evaluated test engines; no tuning on these results. H6 and 90% empirical intervals are required for benchmark reproduction. Research prototype, not an aviation maintenance decision system.

Official saved-prediction evaluation: 10 cycles 6/7 detected; 25 cycles 15/19; 50 cycles 29/33. Four short-term misses remain. No independent model rerun.
