# LSTM development

## Protocol

Five engine-disjoint folds on 80 development engines, 400 retrospective evaluation points. Inner engine split selects epochs; outer refit uses the full fold training partition. Sensor selection and scaling are fitted separately on training partitions. Causal sequences are right-padded and packed; labels are capped for training but evaluation uses uncapped RUL. AdamW, normalized MSE, gradient clipping and resumable epoch checkpoints are used. The remaining 20 original validation engines were not used in this CV, but were previously used in development.

## Experiments

| Configuration | RMSE | MAE | Critical RMSE |
|---|---:|---:|---:|
| Baseline S30 | 38.113876 | 26.467585 | 6.360789 |
| S20 | 37.374055 | 25.803915 | 7.442494 |
| S50 | 35.299787 | 23.027903 | 4.239401 |
| S75 | 33.200784 | 21.942896 | 3.997784 |
| E01_S100 | 33.997819 | 22.111099 | 4.728562 |
| E02_S125 | 34.080582 | 22.445179 | 5.197445 |
| E03_S150 | 32.827595 | 21.421452 | 5.933982 |
| E04_H128 | 33.553612 | 21.844565 | 4.185042 |
| E05_L1 | 34.501483 | 23.303006 | 6.020757 |
| E06_L3 | 33.542868 | 22.501632 | 5.698066 |
| E07_D35 | 35.750584 | 24.271343 | 6.262526 |
| E08_LR0005 | 35.404643 | 23.340112 | 4.720185 |
| F01_Age | 34.485376 | 22.441966 | 5.492122 |
| F02_Deviation | 37.790804 | 25.956690 | 6.848668 |
| F03_Combined | 37.718840 | 24.928836 | 4.823728 |
| F04_Deviation_S150 | 37.071476 | 25.006815 | 6.936469 |
| F05_Deviation_C150 | 38.741237 | 26.053161 | 6.891767 |
| F06_Deviation_C200 | 39.196699 | 27.293428 | 7.299766 |

S75 was selected for balanced near-failure and overall performance rather than minimum overall RMSE (S150). F0 uses raw varying sensors; F1 adds age, F2 initial deviations, F3 both. Advanced feature variants did not improve the selected balance. Fold-selected epochs were 10, 5, 18, 8, 22; median 10 used for final refit on 100 engines / 20,631 rows. Training used Colab Tesla T4; local CPU inference verified. See `reports/FD001/lstm_final_comparison.csv` and `configs/lstm_optimization/`, `configs/lstm_advanced/`. Full fold checkpoints and experiment histories are retained in local backups, not distributed by Git.

To reproduce a development experiment with data and CV plan available: `python -m src.models.lstm_experiment --config configs/lstm_experiment.yaml --device cpu --folds 5 --output reports/FD001/lstm_reproduction`. Use a new output directory for changed configurations. Exact GPU training reproduction is not established.
