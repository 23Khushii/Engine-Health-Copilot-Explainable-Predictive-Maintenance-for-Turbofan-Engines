"""Nested engine-level baseline experiment; official test data is not used."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.preprocessing.sequence_pipeline import SequencePipeline
from src.evaluation.cross_validation import load_development_data, get_fold_data, create_evaluation_points, validate_engine_folds
from src.models.rul_target_experiment import load_cv_plan, create_inner_split
from src.evaluation.metrics import evaluate_model
from .lstm_training import train_model, predict

def run(epochs=100, folds=5, device=None, output='reports/FD001/lstm_baseline'):
    import torch
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if not 1 <= folds <= 5: raise ValueError('Invalid fold count')
    raw = load_development_data('FD001'); config = load_cv_plan('FD001')
    validate_engine_folds(config['folds'], sorted(raw.engine_id.unique()))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    results = []
    for fold in config['folds'][:folds]:
        fid = fold['fold_id']; outer, evaluation = get_fold_data(raw, fold)
        fit, stop = create_inner_split(outer, random_state=42+fid)
        pipe = SequencePipeline(30,175).fit(fit)
        _, selected, history = train_model(pipe.transform(fit, complete_lifetimes=True), pipe.transform(stop, complete_lifetimes=True), epochs=epochs, seed=42+fid, device=device, checkpoint=output/f'fold_{fid}_inner.pt')
        pd.DataFrame(history).to_csv(output/f'fold_{fid}_inner_history.csv', index=False)
        pipe = SequencePipeline(30,175).fit(outer)
        points = create_evaluation_points(evaluation, fractions=config['observation_fractions'], min_observed_cycles=config['min_observed_cycles'])
        batch = pipe.transform(evaluation, points=points, complete_lifetimes=True)
        model, _, history = train_model(pipe.transform(outer, complete_lifetimes=True), epochs=selected, seed=42+fid, device=device, checkpoint=output/f'fold_{fid}_outer.pt')
        pd.DataFrame(history).to_csv(output/f'fold_{fid}_outer_history.csv', index=False)
        pred = np.clip(predict(model,batch,device),0,175)
        report = batch.keys.copy(); report['Actual_RUL']=batch.actual_rul; report['Predicted_RUL']=pred; report['Fold']=fid
        expected = points.sort_values(['engine_id','cycle']).reset_index(drop=True)
        if not report[['engine_id','cycle']].equals(expected[['engine_id','cycle']]) or not np.array_equal(batch.actual_rul, expected.RUL): raise ValueError('Evaluation point mismatch')
        report.to_csv(output/f'fold_{fid}_predictions.csv', index=False); results.append(report)
        print('Fold',fid,'epochs',selected,evaluate_model(batch.actual_rul,pred),flush=True)
    result=pd.concat(results,ignore_index=True); result.to_csv(output/'predictions.csv',index=False)
    metrics=evaluate_model(result.Actual_RUL,result.Predicted_RUL)
    pd.DataFrame([metrics]).to_csv(output/'metrics.csv',index=False); print(metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=100); p.add_argument('--folds',type=int,default=5); p.add_argument('--device'); p.add_argument('--output',default='reports/FD001/lstm_baseline'); run(**vars(p.parse_args()))
