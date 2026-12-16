"""Reproduce saved official FD001 metrics; no live model execution or tuning."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from .charts import _style
from .client import DashboardError

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports'/'FD001'/'official_test'
MODELS={'XGBoost':'XGBoost_RUL','LSTM':'LSTM_RUL','Hybrid_Ensemble':'Ensemble_RUL'}
SCOPES=('Overall','RUL<=25','RUL<=50')
METRICS=('MAE','RMSE','NASA_Score','Mean_NASA_Score','R2','Prediction_Bias','Late_Prediction_Rate','Number_of_Predictions')


def require(ok,message):
    if not ok: raise DashboardError('Invalid official benchmark: '+message)


def evaluate(predictions):
    cols=['engine_id','cycle',*MODELS.values(),'Actual_RUL']
    require(list(predictions.columns)==cols,'unexpected prediction columns')
    p=predictions
    require(len(p)==100 and all(pd.api.types.is_numeric_dtype(p[k]) for k in cols),'expected 100 numeric endpoints')
    require(np.isfinite(p.to_numpy(dtype=float)).all(),'nonfinite data')
    require(set(p.engine_id)==set(range(1,101)) and (p.cycle>=1).all() and (p.cycle%1==0).all(),'invalid engine or cycle keys')
    require((p[list(MODELS.values())+['Actual_RUL']]>=0).all().all(),'negative RUL')
    require(np.allclose(p.Ensemble_RUL,.55*p.XGBoost_RUL+.45*p.LSTM_RUL,atol=.001,rtol=0),'hybrid mismatch')
    rows=[]
    for model,col in MODELS.items():
        for scope in SCOPES:
            f=p if scope=='Overall' else p[p.Actual_RUL<=int(scope.split('<=')[1])]
            y=f.Actual_RUL.to_numpy(float);d=f[col].to_numpy(float)-y
            require(len(y)>1 and np.sum((y-y.mean())**2)>0,'insufficient scope data')
            score=float(np.expm1(np.where(d<0,-d/13,d/10)).sum())
            rows.append(dict(Model=model,Scope=scope,MAE=np.abs(d).mean(),RMSE=np.sqrt((d*d).mean()),NASA_Score=score,Mean_NASA_Score=score/len(y),R2=1-(d*d).sum()/((y-y.mean())**2).sum(),Prediction_Bias=d.mean(),Late_Prediction_Rate=(d>0).mean()*100,Number_of_Predictions=len(y)))
    result=pd.DataFrame(rows)
    require(np.isfinite(result[list(METRICS)].to_numpy()).all(),'nonfinite metric')
    return result


def load_benchmark(directory=REPORT):
    try:
        p=pd.read_csv(Path(directory)/'predictions.csv')
        saved=pd.read_csv(Path(directory)/'model_comparison.csv')
    except (OSError,ValueError,pd.errors.ParserError) as exc:
        raise DashboardError('Official benchmark files missing or unreadable. Restore reports/FD001/official_test from Git.') from exc
    metrics=evaluate(p)
    require(set(saved.columns)==set(metrics.columns) and len(saved)==len(metrics) and not saved.duplicated(['Model','Scope']).any(),'comparison table mismatch')
    aligned=metrics.merge(saved,on=['Model','Scope'],suffixes=('_computed','_saved'),validate='one_to_one')
    require(len(aligned)==len(metrics),'missing benchmark model or scope')
    for key in METRICS:
        require(pd.api.types.is_numeric_dtype(aligned[key+'_saved']) and np.allclose(aligned[key+'_computed'],aligned[key+'_saved'],rtol=1e-6,atol=1e-6),f'{key} differs from saved report')
    return p,metrics


def comparison_chart(metrics,scope='Overall'):
    f=metrics[metrics.Scope==scope]
    fig=go.Figure()
    for name in ('MAE','RMSE'):
        fig.add_bar(x=f.Model.tolist(),y=f[name].tolist(),name=name)
    fig.update_layout(barmode='group',legend_title_text=None)
    fig.update_yaxes(title='Error (cycles)',rangemode='tozero')
    return _style(fig,360)


def prediction_chart(p,model='Hybrid_Ensemble'):
    col=MODELS[model];upper=max(p.Actual_RUL.max(),p[col].max())
    fig=go.Figure(go.Scatter(x=p.Actual_RUL.tolist(),y=p[col].tolist(),mode='markers',text=p.engine_id.tolist(),name=model,hovertemplate='Engine %{text}<br>Actual %{x:.2f}<br>Predicted %{y:.2f}<extra></extra>'))
    fig.add_scatter(x=[0,upper],y=[0,upper],mode='lines',name='Perfect prediction',line=dict(dash='dash',color='#94A3B8'))
    fig.update_xaxes(title='Actual RUL (cycles)');fig.update_yaxes(title='Predicted RUL (cycles)')
    return _style(fig,410)
