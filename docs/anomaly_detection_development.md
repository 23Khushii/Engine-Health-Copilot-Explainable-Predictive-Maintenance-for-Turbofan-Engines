# Anomaly detection development

## Protocol
FD001, 80 development engines, five engine-wise folds. The other 20 training engines were excluded from selection. Reference observations are early-life proxies, not verified healthy labels. Features are causal and engine-local. A0 raw sensors; A1 raw and rolling mean/std; A2 raw and initial deviations; A3 combines all. Rolling window 10. Reference windows 20/30/50, trees 100/200/300, percentiles 95/97.5/99. 180 fits, 540 fold-level threshold evaluations. Thresholds are fitted on training reference scores, not independently calibrated.

## Selection
A3, 20 reference cycles, 200 trees, 99th percentile, seed 42. Selected by separation (late minus early alert rate), with progression as a secondary diagnostic. Early means first 20 cycles; late means RUL <=25. Mean within-engine Spearman progression 0.789484. Early observation alert rate 1.1875%, late 100%, separation 0.988125. A2 offers stronger progression but was not selected.

## Persistence
|   Persistence |   Engines |   Early_Alert_Rate |   Late_Alert_Rate |   Early_Engine_Alert_Rate |   Late_Engine_Detection_Rate |   Ever_Detection_Rate |   Median_First_Alert_RUL |   Mean_First_Alert_RUL |
|--------------:|----------:|-------------------:|------------------:|--------------------------:|-----------------------------:|----------------------:|-------------------------:|-----------------------:|
|      1.000000 | 80.000000 |           0.011875 |          1.000000 |                  0.150000 |                     1.000000 |              1.000000 |                61.000000 |              87.112500 |
|      3.000000 | 80.000000 |           0.001250 |          0.999519 |                  0.012500 |                     1.000000 |              1.000000 |                48.000000 |              54.787500 |
|      5.000000 | 80.000000 |           0.000000 |          0.998558 |                  0.000000 |                     1.000000 |              1.000000 |                45.500000 |              48.187500 |
|     10.000000 | 80.000000 |           0.000000 |          0.983173 |                  0.000000 |                     1.000000 |              1.000000 |                39.000000 |              41.287500 |

P5 selected to suppress isolated alerts while retaining earlier confirmation than P10. P5 first-alert RUL range 22–105, median 45.5, quartiles 35 and 57.25, mean 48.1875. No observed early-life engine alerts and all 80 engines alerted during late life. These are exploratory proxy results, not fault detection accuracy or a guaranteed warning horizon.

## Reproduction
```bash
python -m src.anomaly_detection.anomaly_experiment
python -m src.anomaly_detection.anomaly_persistence
python -m src.anomaly_detection.final_anomaly
```

## Evidence
Reports in `reports/FD001/anomaly_experiment`, `anomaly_persistence` and `final_anomaly`. Audit recomputed fold aggregates, all persistence flags and per-engine early/late rates and first-alert RUL from saved scores. It did not independently refit the models. Figures use held-out development scores, not final training scores.

![score distribution](../reports/FD001/anomaly_persistence/figures/score_distribution.png)
![engine trajectories](../reports/FD001/anomaly_persistence/figures/engine_trajectories.png)
![feature comparison](../reports/FD001/anomaly_persistence/figures/feature_comparison.png)
![threshold sensitivity](../reports/FD001/anomaly_persistence/figures/threshold_sensitivity.png)
![persistence comparison](../reports/FD001/anomaly_persistence/figures/persistence_comparison.png)
![first alert rul](../reports/FD001/anomaly_persistence/figures/first_alert_rul.png)
