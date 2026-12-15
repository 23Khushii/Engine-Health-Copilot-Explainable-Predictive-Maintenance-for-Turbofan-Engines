"""Resumable FD001 development CV. Use one process per output directory."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import torch
import yaml
from src.preprocessing.sequence_pipeline import SequencePipeline
from src.preprocessing.sequence_artifacts import save_pipeline
from src.evaluation.cross_validation import load_development_data, get_fold_data, create_evaluation_points, validate_engine_folds
from src.models.rul_target_experiment import load_cv_plan, create_inner_split
from src.evaluation.metrics import evaluate_model
from .lstm_training import train_model, predict

DEFAULTS = dict(sequence_length=30,rul_cap=175,hidden_size=64,num_layers=2,dropout=.2,batch_size=128,lr=.001,epochs=100,patience=15,target_scale=175.,feature_mode="F0")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)); tmp.replace(path)

def write_csv(path, frame):
    tmp = path.with_suffix('.tmp'); frame.to_csv(tmp,index=False); tmp.replace(path)

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if isinstance(cfg, dict):
        cfg.setdefault("feature_mode", "F0")
    if not isinstance(cfg,dict) or set(cfg)!=set(DEFAULTS): raise ValueError('Unexpected configuration keys')
    for k in ('sequence_length','rul_cap','hidden_size','num_layers','batch_size','epochs','patience'):
        if type(cfg[k]) is not int or cfg[k]<1: raise ValueError(k)
    for k in ('dropout','lr','target_scale'):
        if type(cfg[k]) not in (int,float) or not np.isfinite(cfg[k]): raise ValueError(k)
    if not 0<=cfg['dropout']<1 or min(cfg['lr'],cfg['target_scale'])<=0: raise ValueError('Invalid training parameters')
    if cfg["feature_mode"] not in ("F0","F1","F2","F3"):
        raise ValueError("Invalid feature mode")
    return cfg

def verify_predictions(report, points, fid, cap):
    expected=points.sort_values(['engine_id','cycle']).reset_index(drop=True)
    if list(report.columns)!=['engine_id','cycle','Actual_RUL','Predicted_RUL','Fold']: raise ValueError('Prediction schema mismatch')
    if not np.array_equal(report[['engine_id','cycle']].to_numpy(),expected[['engine_id','cycle']].to_numpy()) or not np.array_equal(report.Actual_RUL,expected.RUL): raise ValueError('Evaluation point mismatch')
    if not (report.Fold==fid).all() or not np.isfinite(report.Predicted_RUL).all() or not report.Predicted_RUL.between(0,cap).all(): raise ValueError('Invalid predictions')

def completed_fold(folder, points, fid, cap):
    marker=folder/'complete.json'
    if not marker.exists(): return None
    hashes=json.loads(marker.read_text())
    required={'inner.pt','outer.pt','inner.ckpt','outer.ckpt','inner_history.csv','outer_history.csv','preprocessing.joblib','predictions.csv'}
    if set(hashes)!=required or any(digest(folder/name)!=h for name,h in hashes.items()): raise ValueError('Completed fold artifact integrity failure')
    report=pd.read_csv(folder/'predictions.csv'); verify_predictions(report,points,fid,cap); return report

def run(config, output, device=None, folds=5, only_fold=None):
    cfg=load_config(config); device=str(torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu')))
    if not 1<=folds<=5 or (only_fold is not None and not 1<=only_fold<=folds): raise ValueError('Invalid fold selection')
    raw=load_development_data('FD001'); plan=load_cv_plan('FD001'); validate_engine_folds(plan['folds'],sorted(raw.engine_id.unique()))
    root=Path(output); root.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),Path(__file__).with_name('lstm_training.py'),Path(__file__).with_name('lstm_checkpoint.py'),Path(__file__).with_name('lstm_model.py')]
    sources+=list(Path(__file__).parents[1].joinpath('preprocessing').glob('sequence_*.py'))
    signature=dict(config=cfg,plan=plan,folds=folds,device=device,python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,gpu=torch.cuda.get_device_name(0) if device.startswith('cuda') else None,data=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest(),sources={p.name:digest(p) for p in sources})
    manifest=root/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=signature: raise ValueError('Experiment signature mismatch; use a new output directory')
    else:
        if any(root.iterdir()): raise ValueError('Nonempty output without manifest')
        write_json(manifest,signature)
    kwargs={k:v for k,v in cfg.items() if k not in ('sequence_length','rul_cap','epochs','feature_mode')}
    results=[]
    for fold in plan['folds'][:folds]:
        fid=fold['fold_id']; outer,evaluation=get_fold_data(raw,fold)
        points=create_evaluation_points(evaluation,fractions=plan['observation_fractions'],min_observed_cycles=plan['min_observed_cycles'])
        folder=root/f'fold_{fid}'; folder.mkdir(exist_ok=True)
        report=completed_fold(folder,points,fid,cfg['rul_cap'])
        if report is not None:
            print('Verified completed fold',fid,flush=True); results.append(report); continue
        if only_fold is not None and fid!=only_fold: continue
        fit,stop=create_inner_split(outer,random_state=42+fid)
        pipe=SequencePipeline(cfg['sequence_length'],cfg['rul_cap'],cfg['feature_mode']).fit(fit)
        def train_stage(name, train, stop=None, epochs=cfg['epochs']):
            ck=folder/f'{name}.ckpt'
            model,selected,history=train_model(train,stop,epochs=epochs,seed=42+fid,device=device,checkpoint=folder/f'{name}.pt',resume_path=ck,resume=ck.exists(),**kwargs)
            write_csv(folder/f'{name}_history.csv',pd.DataFrame(history))
            # Recreate best artifact even if recovery skipped all epochs.
            torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=selected,input_size=train.inputs.shape[-1],hidden_size=cfg['hidden_size'],num_layers=cfg['num_layers'],dropout=cfg['dropout'],target_scale=cfg['target_scale']),folder/f'{name}.pt')
            return model,selected
        _,selected=train_stage('inner',pipe.transform(fit,complete_lifetimes=True),pipe.transform(stop,complete_lifetimes=True))
        pipe=SequencePipeline(cfg['sequence_length'],cfg['rul_cap'],cfg['feature_mode']).fit(outer); save_pipeline(pipe,folder/'preprocessing.joblib')
        batch=pipe.transform(evaluation,points=points,complete_lifetimes=True)
        model,_=train_stage('outer',pipe.transform(outer,complete_lifetimes=True),epochs=selected)
        report=batch.keys.copy(); report['Actual_RUL']=batch.actual_rul; report['Predicted_RUL']=np.clip(predict(model,batch,device)*cfg['target_scale'],0,cfg['rul_cap']); report['Fold']=fid
        verify_predictions(report,points,fid,cfg['rul_cap']); write_csv(folder/'predictions.csv',report)
        names=['inner.pt','outer.pt','inner.ckpt','outer.ckpt','inner_history.csv','outer_history.csv','preprocessing.joblib','predictions.csv']
        write_json(folder/'complete.json',{n:digest(folder/n) for n in names}); results.append(report)
        print('Completed fold',fid,'selected epochs',selected,flush=True)
    if results:
        result=pd.concat(results,ignore_index=True); write_csv(root/'predictions.csv',result)
        rows=[]
        for label,subset in [('Overall',result),('RUL<=25',result[result.Actual_RUL<=25]),('RUL<=50',result[result.Actual_RUL<=50])]:
            if len(subset): rows.append(dict(Scope=label,Completed_Folds=result.Fold.nunique(),**evaluate_model(subset.Actual_RUL,subset.Predicted_RUL)))
        write_csv(root/'metrics.csv',pd.DataFrame(rows)); print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print(f'Completed {len(results)}/{folds} folds',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/lstm_experiment.yaml'); p.add_argument('--output',required=True); p.add_argument('--device'); p.add_argument('--folds',type=int,default=5); p.add_argument('--only-fold',type=int); run(**vars(p.parse_args()))
