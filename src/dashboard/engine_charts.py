"""Interactive plots using validated API values, no model execution."""
import math
import plotly.graph_objects as go
from .charts import _style
from .engine import HORIZONS,top_attributions


def line(fig,frame,field,label,color,dash=None):
    fig.add_trace(go.Scatter(x=frame.cycle.tolist(),y=frame[field].tolist(),name=label,mode='lines',line=dict(color=color,width=2,dash=dash),hovertemplate='%{x}: %{y:.3f}<extra>'+label+'</extra>'))


def finish(fig,y,height=350):
    _style(fig,height)
    fig.update_layout(legend_title_text=None,legend=dict(orientation='h',y=-.23,x=0),margin=dict(b=90),hovermode='x unified')
    fig.update_xaxes(title='Observed cycle')
    fig.update_yaxes(title=y)
    return fig


def rul_chart(snapshot):
    f=snapshot.history;fig=go.Figure()
    fig.add_trace(go.Scatter(x=f.cycle.tolist(),y=f.RUL_Lower.tolist(),mode='lines',line=dict(width=0),name='Lower RUL',showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=f.cycle.tolist(),y=f.RUL_Upper.tolist(),mode='lines',line=dict(width=0),fill='tonexty',fillcolor='rgba(96,165,250,0.18)',name='90% empirical interval',hoverinfo='skip'))
    line(fig,f,'Ensemble_RUL','Hybrid RUL','#60A5FA')
    line(fig,f,'XGBoost_RUL','XGBoost','#FBBF24','dot')
    line(fig,f,'LSTM_RUL','LSTM','#A78BFA','dash')
    fig.update_yaxes(rangemode='tozero')
    return finish(fig,'Predicted RUL (cycles)',410)


def health_history_chart(snapshot):
    f=snapshot.history;fig=go.Figure()
    for low,high,color in [(0,20,'rgba(248,113,113,.11)'),(20,40,'rgba(251,146,60,.07)'),(40,60,'rgba(250,204,21,.06)'),(60,80,'rgba(96,165,250,.06)'),(80,100,'rgba(52,211,153,.07)')]:
        fig.add_hrect(y0=low,y1=high,fillcolor=color,line_width=0,layer='below')
    line(fig,f,'Health_Index','Health index','#60A5FA')
    fig.update_yaxes(range=[0,100])
    return finish(fig,'Health index / 100')


def anomaly_chart(snapshot):
    f=snapshot.history;fig=go.Figure()
    line(fig,f,'Anomaly_Score','Anomaly score','#60A5FA')
    line(fig,f,'Anomaly_Threshold','Threshold','#FBBF24','dash')
    flagged=f[f.Persistent_Alert]
    fig.add_trace(go.Scatter(x=flagged.cycle.tolist(),y=flagged.Anomaly_Score.tolist(),mode='markers',marker=dict(color='#F87171',size=6),name='Persistent alert'))
    return finish(fig,'Isolation Forest score')


def risk_history_chart(snapshot):
    fig=go.Figure()
    for h,c in zip(HORIZONS,('#F87171','#FB923C','#60A5FA')):
        line(fig,snapshot.history,f'Risk_{h}',f'{h}-cycle score',c)
    fig.add_hline(y=50,line_dash='dash',line_color='#94A3B8',annotation_text='Alert cutoff 50')
    fig.update_yaxes(range=[0,103])
    return finish(fig,'Heuristic urgency / 100')


def attribution_chart(mapping,count=10,label='Raw XGBoost SHAP (cycles)'):
    rows=top_attributions(mapping,count); names=[k for k,v in rows]; vals=[v for k,v in rows]
    fig=go.Figure(go.Bar(y=names,x=vals,orientation='h',marker_color=['#F87171' if v<0 else '#34D399' for v in vals],hovertemplate='%{y}: %{x:.4f}<extra></extra>'))
    _style(fig,max(280,34*len(rows)+80));fig.update_yaxes(autorange='reversed',automargin=True);fig.update_xaxes(title=label,zeroline=True,zerolinecolor='#94A3B8');return fig


def decomposition_chart(explanation,count=6):
    h=explanation['hybrid'];weights=explanation['weighted_feature_shap'];top=top_attributions(weights,count)
    rest=math.fsum(v for k,v in weights.items() if k not in dict(top))
    labels=['Weighted XGB baseline']+[k for k,v in top]+['Other features','XGB clipping','Weighted LSTM output','Reconstructed hybrid']
    vals=[h['Weighted_XGB_Baseline']]+[v for k,v in top]+[rest,h['Weighted_XGB_Clipping'],h['Weighted_LSTM_Output'],0]
    fig=go.Figure(go.Waterfall(x=labels,y=vals,measure=['absolute']+['relative']*(len(labels)-2)+['total'],increasing=dict(marker_color='#34D399'),decreasing=dict(marker_color='#F87171'),totals=dict(marker_color='#60A5FA'),connector=dict(line_color='#64748B')))
    _style(fig,470);fig.update_xaxes(tickangle=-35,automargin=True);fig.update_yaxes(title='Contribution (cycles)');fig.update_layout(margin=dict(b=130));return fig
