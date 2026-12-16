"""Engine analysis view. Session holds only the currently selected engine."""
import json
from time import perf_counter
import pandas as pd
from .client import DashboardError
from .engine import (load_engine,parse_explanation,history_csv,assessment_json,HORIZONS,top_attributions)
from .engine_charts import (rul_chart,health_history_chart,anomaly_chart,risk_history_chart,attribution_chart,decomposition_chart)
from .fleet import parse_fleet


def render(client):
    import streamlit as st
    st.title('Individual Engine Analysis')
    st.caption('ENGINE HEALTH COPILOT / NASA C-MAPSS FD001 / TEST HISTORIES')
    st.warning('Simulated, fixed observed histories. Research demonstration only; not live telemetry or certified maintenance guidance.')
    state=st.session_state
    with st.sidebar:
        st.header('Engine controls')
        st.code(client.base_url,language=None)
        try:
            client.health()
            fleet=parse_fleet(client.fleet(0),0)
        except DashboardError as exc:
            st.error(str(exc));st.stop()
        st.success('API reachable · fleet validated')
        ids=fleet.frame.engine_id.tolist()
        labels={int(row.engine_id):f'ENG-{row.engine_id} · Rank {row.Fleet_Rank} · {row.Maintenance_Priority}' for row in fleet.frame.itertuples()}
        engine_id=int(st.selectbox('Select engine',ids,format_func=lambda x: labels[int(x)],key='engine_selector'))
        refresh=st.button('Refresh engine from API',width='stretch')
    key=(client.base_url,engine_id)
    if refresh or state.get('engine_cache_key')!=key:
        for name in ('engine_snapshot','engine_explanation','engine_cache_key','engine_elapsed'):
            state.pop(name,None)
    if 'engine_snapshot' not in state:
        try:
            t=perf_counter()
            with st.spinner('Loading engine assessment and complete observed history…'):
                snapshot=load_engine(client,engine_id)
            state['engine_snapshot']=snapshot
            state['engine_cache_key']=key
            state['engine_elapsed']=perf_counter()-t
        except DashboardError as exc:
            st.error(str(exc));st.stop()
    snapshot=state['engine_snapshot'];a=snapshot.latest
    st.sidebar.caption(f'Assessment + history + validation: {state["engine_elapsed"]:.2f} s · session snapshot')
    st.sidebar.caption('Refresh to request a new snapshot. Changing engine clears its previous explanation.')
    st.subheader(f'ENG-{engine_id} · {a["Health_Status"]}')
    cols=st.columns(4)
    for col,label,value in zip(cols,('Predicted RUL (cycles)','Health index / 100','Observed cycle','Persistent anomaly'),(f'{a["Ensemble_RUL"]:.2f}',f'{a["Health_Index"]:.2f}',a['cycle'],'Detected' if a['Persistent_Alert'] else 'Not detected')):
        col.metric(label,value,border=True)
    st.caption(f'90% empirical interval: {a["RUL_Lower"]:.2f}–{a["RUL_Upper"]:.2f} cycles. No formal coverage guarantee. Health index is not a physical health measurement.')
    st.markdown('**Model estimates and disagreement**')
    cols=st.columns(3)
    for col,label,k in zip(cols,('XGBoost RUL','LSTM RUL','Absolute disagreement'),('XGBoost_RUL','LSTM_RUL','Model_Disagreement')):
        col.metric(label,f'{a[k]:.2f} cycles')
    st.caption('Hybrid uses 55% XGBoost and 45% LSTM. Model disagreement is not calibrated uncertainty.')
    st.markdown('**Failure risk at the latest observed cycle**')
    cols=st.columns(3)
    for col,h in zip(cols,HORIZONS):
        col.metric(f'{h}-cycle score',f'{a[f"Risk_{h}"]:.2f} / 100',border=True)
        col.caption(f'{a[f"Risk_Category_{h}"]} · '+('Alert' if a[f'Risk_{h}']>=50 else 'Below alert cutoff'))
    st.caption('R2 heuristic urgency scores, not probabilities. A score of zero does not establish absence of risk.')
    st.divider()
    st.subheader('Observed degradation history')
    st.caption(f'{len(snapshot.history)} observed cycles. No future trajectory extrapolated.')
    st.plotly_chart(rul_chart(snapshot),width='stretch',config={'displaylogo':False},key='engine_rul_plot')
    left,right=st.columns(2)
    with left:
        st.markdown('**Health index over time**')
        st.plotly_chart(health_history_chart(snapshot),width='stretch',config={'displaylogo':False},key='engine_health_plot')
    with right:
        st.markdown('**Anomaly progression**')
        st.plotly_chart(anomaly_chart(snapshot),width='stretch',config={'displaylogo':False},key='engine_anomaly_plot')
    st.markdown('**Failure risk progression**')
    st.plotly_chart(risk_history_chart(snapshot),width='stretch',config={'displaylogo':False},key='engine_risk_plot')
    c,d=st.columns(2)
    c.download_button('Download engine assessment JSON',assessment_json(snapshot),f'fd001_engine_{engine_id}_assessment.json','application/json')
    d.download_button('Download engine history CSV',history_csv(snapshot),f'fd001_engine_{engine_id}_history.csv','text/csv')
    with st.expander('Full observed history'):
        st.dataframe(snapshot.history,width='stretch',hide_index=True)
    st.divider()
    st.subheader('Explainability · TreeSHAP')
    st.caption('Explains XGBoost prediction contributions, not physical failure causes. LSTM has output-level contribution only.')
    if st.button('Load SHAP explanation',width='stretch',key='load_engine_shap'):
        try:
            with st.spinner('Computing SHAP and checking reconciliation…'):
                state['engine_explanation']=parse_explanation(client.explain(engine_id),snapshot)
        except DashboardError as exc:
            state.pop('engine_explanation',None);st.error(str(exc))
    exp=state.get('engine_explanation')
    if exp is None:
        st.info('Load an explanation for the latest observed cycle when needed.')
        return
    h=exp['hybrid'];x=exp['xgboost']
    st.success(f'Additive reconciliation validated · absolute hybrid error {abs(h["Hybrid_RUL"]-h["Reconstructed_Hybrid"]):.6f} cycles')
    view=st.radio('Attribution view',['Engineered features','Sensor groups'],horizontal=True,key='engine_attribution_view')
    mapping=exp['feature_shap'] if view=='Engineered features' else exp['sensor_shap']
    st.plotly_chart(attribution_chart(mapping,10),width='stretch',config={'displaylogo':False},key='engine_attribution_plot')
    st.caption('Top 10 by absolute signed contribution. Sensor grouping sums signed contributions; opposing effects can cancel.')
    st.markdown('**Hybrid decomposition**')
    st.plotly_chart(decomposition_chart(exp),width='stretch',config={'displaylogo':False},key='engine_decomposition_plot')
    st.caption('55% weighted XGBoost baseline and feature contributions, clipping adjustment, plus 45% LSTM output. Other features includes all undisplayed weighted features.')
    with st.expander('Numerical reconciliation and all contributions'):
        st.json(h)
        st.dataframe(pd.DataFrame(top_attributions(exp['feature_shap'],len(exp['feature_shap'])),columns=['Feature','Raw SHAP']),hide_index=True,width='stretch')
    st.text(exp['limitation'])
    st.download_button('Download explanation JSON',json.dumps(exp,indent=2,allow_nan=False),f'fd001_engine_{engine_id}_shap.json','application/json')
