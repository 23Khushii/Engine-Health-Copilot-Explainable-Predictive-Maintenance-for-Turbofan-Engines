"""Plotly figures derived from a validated snapshot."""
import plotly.express as px
import plotly.graph_objects as go

from .fleet import PRIORITIES, PRIORITY_COLORS, priority_counts


def _style(fig, height=330):
    fig.update_layout(template='plotly_dark', height=height, paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=15,t=15,b=12),
                      font=dict(color='#E2E8F0', size=12), legend_title_text='Priority',
                      hoverlabel=dict(bgcolor='#172336',font_color='#F1F5F9'))
    fig.update_xaxes(gridcolor='#29374B', zerolinecolor='#29374B')
    fig.update_yaxes(gridcolor='#29374B', zerolinecolor='#29374B')
    return fig


def priority_chart(snapshot):
    d = priority_counts(snapshot)
    fig = go.Figure(go.Bar(x=d.Engines.tolist(), y=d.Priority.tolist(), orientation='h',
                           marker_color=[PRIORITY_COLORS[p] for p in d.Priority],
                           text=d.Engines.tolist(), textposition='outside', cliponaxis=False,
                           hovertemplate='%{y}: %{x} engines<extra></extra>'))
    fig.update_yaxes(autorange='reversed', categoryorder='array', categoryarray=list(PRIORITIES))
    fig.update_xaxes(title='Engines', range=[0,max(d.Engines)*1.2+1], rangemode='tozero')
    return _style(fig)


def health_chart(snapshot):
    fig = px.scatter(snapshot.frame, x='Ensemble_RUL', y='Health_Index', color='Maintenance_Priority',
                     color_discrete_map=PRIORITY_COLORS, category_orders={'Maintenance_Priority':list(PRIORITIES)},
                     hover_data={'engine_id':True,'Fleet_Rank':True,'RUL_Lower':':.2f','RUL_Upper':':.2f',
                                 'Ensemble_RUL':':.2f','Health_Index':':.2f','Persistent_Alert':True},
                     labels={'Ensemble_RUL':'Predicted RUL (cycles)','Health_Index':'Health index / 100',
                             'engine_id':'Engine','Fleet_Rank':'Rank','RUL_Lower':'RUL lower','RUL_Upper':'RUL upper',
                             'Persistent_Alert':'Persistent anomaly','Maintenance_Priority':'Priority'})
    fig.update_traces(marker=dict(size=8,opacity=.85,line=dict(width=.5,color='#101722')))
    fig.update_yaxes(range=[-3,103])
    _style(fig,370)
    fig.update_layout(legend=dict(orientation='h',y=-.22,x=0),margin=dict(b=85))
    return fig
