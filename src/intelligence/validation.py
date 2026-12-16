import numpy as np
import pandas as pd
KEYS=['engine_id','cycle']

def validate_output(frame, history, latest=True):
    expected = history.groupby('engine_id').tail(1) if latest else history
    result = frame.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(result[KEYS], expected[KEYS].sort_values(KEYS).reset_index(drop=True), check_dtype=False)
    if result.columns.duplicated().any() or result.isna().any().any() or 'Actual_RUL' in result or 'RUL' in result:
        raise ValueError('Invalid inference output')
    if not np.isfinite(result.select_dtypes(include='number').to_numpy()).all(): raise ValueError('Nonfinite output')
    if not (result.Health_Configuration.eq('H6').all() and result.Risk_Method.eq('R2').all() and result.Target_Coverage.eq(.9).all()): raise ValueError('Unexpected configuration')
    if not np.allclose(result.Ensemble_RUL,.55*result.XGBoost_RUL+.45*result.LSTM_RUL,atol=.001,rtol=0): raise ValueError('Fusion mismatch')
    if not ((result.RUL_Lower>=0)&(result.RUL_Lower<=result.Ensemble_RUL)&(result.Ensemble_RUL<=result.RUL_Upper)&result.Health_Index.between(0,100)).all(): raise ValueError('Invalid health bounds')
    r=result[['Risk_10','Risk_25','Risk_50']].to_numpy()
    if (r<0).any() or (r>100).any() or (np.diff(r,axis=1)<-1e-10).any(): raise ValueError('Invalid risk bounds')
    return result
