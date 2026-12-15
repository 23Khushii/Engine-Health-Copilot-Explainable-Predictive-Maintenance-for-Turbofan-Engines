# Uncertainty model card

## Empirical RUL uncertainty (U2)

Selected predicted-RUL-conditioned symmetric residual intervals using 400 out-of-fold observations from 80 development engines. Default target 90%; 80% and 95% supported. Margins change at 50 and 100 cycles. Lower bounds clipped at zero; upper bounds uncapped. Development 90% coverage 90%, mean width 88.33 cycles; critical coverage 94.03% (63/67), width 15.11 cycles. All-points engine coverage 68.75%. Official benchmark evaluated after selection, without tuning.

```text
 Target_Coverage  Coverage      Width    Winkler  Lower_Miss  Upper_Miss
            0.80      0.86  51.773617  60.481922        0.09        0.05
            0.90      0.92  72.295049  76.309230        0.04        0.04
            0.95      0.99 109.927298 110.407838        0.01        0.00
```

These are empirical conformal-inspired intervals, not formal split-conformal guarantees. Models were selected on development data and refitted on all training engines; repeated engine observations are dependent. The official benchmark was previously evaluated for point prediction. No independent calibration cohort exists. Lower misses mean actual RUL below the lower bound; intervals are not safety guarantees or failure probabilities.

Interface: `UncertaintyInferenceEngine().predict_latest(raw_df, coverage=.9)`. Output adds Target_Coverage, RUL_Lower, RUL_Upper, Interval_Width. Intended for research demonstrations only.
