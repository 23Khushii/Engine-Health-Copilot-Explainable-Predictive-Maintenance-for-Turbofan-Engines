# LSTM model card

Selected S75: 75-cycle sequences, 15 varying sensors, F0, two LSTM layers of 64 hidden units, dropout 0.2, 32-unit ReLU regression head. Packed sequences use the last valid recurrent state. Batch 128, AdamW learning rate 0.001, normalized MSE, cap and target scale 175, seed 42, 10 epochs. Final fit: 100 engines, 20,631 observations, Tesla T4, approximately 25.37 seconds training. Outputs are rescaled and clipped to [0,175].

Artifacts: `lstm_model.pt`, `preprocessing.joblib`, `model_metadata.json` in `models/FD001/final_lstm/`. Load trusted artifacts only. Training checkpoint is not needed for inference.

Development RMSE 33.200784, MAE 21.942896, critical RMSE 3.997784. Official test metrics:

| Model | RMSE | MAE | R² | NASA score | Critical RMSE (RUL ≤ 25) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 19.612500 | 13.722557 | 0.777256 | 1788.386830 | 5.924667 |
| LSTM | 21.068561 | 14.759810 | 0.742954 | 3437.655615 | 4.697820 |
| Hybrid | 18.572968 | 12.639610 | 0.800243 | 1420.194715 | 4.897013 |

The hybrid has positive mean error of 7.506 cycles and a 65% late-prediction rate. Critical results use only 19 engines; near-failure results use 33. Development selection reused 400 correlated retrospective points from 80 engines; it is not an independent estimate. Only FD001 has been evaluated. Cross-version scikit-learn deserialization reproduced the benchmark but is unsupported in general. This is a simulated-data research prototype, not a certified aviation maintenance system.
