"""Streamlit presentation. Backend is the only inference authority."""
from time import perf_counter

from .charts import health_chart, priority_chart
from .client import DashboardError
from .fleet import (PRIORITIES, csv_bytes, display_table, filter_fleet,
                    parse_fleet, review_queue, unselected_urgent)


def render(client):
    import streamlit as st

    st.title('Engine Health Copilot')
    st.caption('FLEET INTELLIGENCE  /  NASA C-MAPSS FD001  /  TEST HISTORIES')
    st.warning('Research demonstration using simulated, fixed observed engine histories. Not live telemetry or certified maintenance guidance.')
    with st.sidebar:
        st.header('Fleet controls')
        st.caption('Review allocation · P1 ranking')
        capacity = st.slider('Review capacity (engines)', 0, 100, 20, step=1)
        st.caption('Capacity selects the first K ranked engines; it is not a maintenance schedule.')
        st.button('Refresh from API', width='stretch', help='Read the current backend snapshot. The server may reuse its cached inference.')
        st.divider()
        st.subheader('Backend connection')
        st.code(client.base_url, language=None)
        try:
            client.health()
        except DashboardError as exc:
            st.error(str(exc))
            st.caption('Start the API in a separate terminal, then refresh.')
            st.stop()
        st.success('API reachable')
        st.caption('Liveness only; inference readiness is checked by the fleet request.')
    try:
        started = perf_counter()
        with st.spinner('Loading fleet assessment from backend…'):
            snapshot = parse_fleet(client.fleet(capacity), capacity)
        elapsed = perf_counter()-started
    except DashboardError as exc:
        st.error(str(exc))
        st.info('Check the API terminal for details. No example predictions are substituted.')
        st.stop()
    s = snapshot.summary
    with st.sidebar:
        st.caption(f'Fleet response + validation: {elapsed:.2f} s')
        st.success('Fleet data validated')
        with st.expander('Model configuration'):
            st.json(snapshot.configuration)
    st.subheader('Fleet overview')
    cols = st.columns(5)
    for col, label, value in zip(cols,
        ('Engines','Mean RUL (cycles)','Mean health / 100','Immediate / urgent','Persistent anomalies'),
        (s['engines'], f"{s['mean_rul']:.2f}", f"{s['mean_health']:.2f}", s['immediate_or_urgent'], s['persistent_alerts'])):
        col.metric(label, value, border=True)
    st.caption('Overview covers the full fleet, independent of filters below. Risk scores are heuristic urgency indices, not probabilities.')
    a,b = st.columns([1,1.35])
    with a:
        st.markdown('**Maintenance priorities**')
        st.plotly_chart(priority_chart(snapshot), width='stretch', config={'displaylogo':False})
    with b:
        st.markdown('**RUL versus health index**')
        st.plotly_chart(health_chart(snapshot), width='stretch', config={'displaylogo':False})
    st.divider()
    st.subheader('Priority review queue')
    q = review_queue(snapshot)
    missed = unselected_urgent(snapshot)
    c1,c2 = st.columns(2)
    c1.metric('Selected for review', f"{len(q)} / {s['engines']}")
    c2.metric('Immediate / urgent not selected', len(missed))
    if not missed.empty:
        st.warning('Review capacity leaves some immediate or urgent flags outside the selected queue: ' + ', '.join(f'ENG-{i}' for i in missed.engine_id) + '. These flags remain visible independently of rank.')
    st.caption('Original P1 order: lowest empirical lower RUL bound, then point RUL, then engine ID. Priority tiers are classified separately.')
    if q.empty:
        st.info('Capacity is zero. No engines selected for review.')
    else:
        st.dataframe(display_table(q), width='stretch', hide_index=True, column_config=_column_config(st))
    st.download_button('Download review queue CSV', csv_bytes(q), 'fd001_review_queue.csv', 'text/csv', disabled=q.empty)
    st.divider()
    st.subheader('Explore all engines')
    left,right = st.columns([2,1])
    with left:
        priorities = st.multiselect('Priority filters', PRIORITIES, default=list(PRIORITIES))
    with right:
        engine = st.selectbox('Engine ID', [None]+sorted(snapshot.frame.engine_id.tolist()), format_func=lambda x: 'All engines' if x is None else f'ENG-{x}')
    f1,f2 = st.columns(2)
    alerts = f1.checkbox('Persistent anomalies only')
    selected = f2.checkbox('Selected for review only')
    filtered = filter_fleet(snapshot, priorities, engine, alerts, selected)
    st.caption(f'{len(filtered)} of {s["engines"]} engines match filters. Original fleet ranks are preserved.')
    if filtered.empty:
        st.info('No engines match the current filters.')
    else:
        st.dataframe(display_table(filtered), width='stretch', hide_index=True, column_config=_column_config(st))
    st.download_button('Download filtered fleet CSV', csv_bytes(filtered), 'fd001_filtered_fleet.csv', 'text/csv', disabled=filtered.empty)
    with st.expander('Research limitations'):
        for item in snapshot.limitations:
            st.text(item)
        st.caption('U2 intervals are empirical, not guaranteed prediction bounds. The health index is not physical health. No operational decisions should be made from this prototype.')
    st.caption('Select Engine analysis in the sidebar to inspect history and SHAP. Copilot chat will be added in the next batch.')


def _column_config(st):
    names = {'Fleet_Rank':'Rank','engine_id':'Engine ID','cycle':'Observed cycle',
             'Health_Status':'Health band','Maintenance_Priority':'Priority',
             'Persistent_Alert':'Persistent anomaly','Selected_For_Review':'Selected', 'Reason_Codes':'Reason codes'}
    config = {k:st.column_config.Column(v) for k,v in names.items()}
    for key,label in [('Ensemble_RUL','RUL (cycles)'),('RUL_Lower','Lower RUL'),('RUL_Upper','Upper RUL'),
                      ('Health_Index','Health / 100'),('Risk_10','Risk 10 / 100'),('Risk_25','Risk 25 / 100'),('Risk_50','Risk 50 / 100')]:
        config[key] = st.column_config.NumberColumn(label, format='%.2f')
    return config
