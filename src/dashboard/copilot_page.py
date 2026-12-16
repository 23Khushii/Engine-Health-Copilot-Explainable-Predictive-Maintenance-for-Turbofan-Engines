"""Interactive Copilot UI. No local inference or unsafe HTML rendering."""
import pandas as pd
from .client import DashboardError
from .conversation import Conversation
from .engine_charts import attribution_chart

SUGGESTIONS = ('Assess engine 81','Which five engines need review first?', 'Summarize the entire fleet','Are failure risk scores actual probabilities?')


def engine_table(rows):
    return pd.DataFrame([{'Engine':e['engine_id'],'Cycle':e['cycle'],'RUL (cycles)':e['Ensemble_RUL'],'Lower RUL':e['RUL_Lower'],'Upper RUL':e['RUL_Upper'],'Health / 100':e['Health_Index'],'Status':e['Health_Status'],'Persistent anomaly':e['Persistent_Alert'],'Risk 10':e['Risk_10'],'Risk 25':e['Risk_25'],'Risk 50':e['Risk_50']} for e in rows])


def render_response(st,r,key):
    status=r['status'];f=r['facts'];intent=r['intent']
    if status=='ok':
        st.caption('Welcome / conversational guidance' if intent=='greeting' else 'Computed facts · deterministic intelligence tools')
        st.text(r['narrative'])
        if intent in ('engine','compare'):
            st.dataframe(engine_table(f['engines']),hide_index=True,width='stretch')
        elif intent=='explain':
            st.dataframe(engine_table([f['engine']]),hide_index=True,width='stretch')
            st.plotly_chart(attribution_chart(f['top_xgb_shap'],5),key=key+'_shap',width='stretch',config={'displaylogo':False})
            st.caption(f['attribution_limitation'])
            with st.expander('Hybrid reconciliation values'): st.json(f['hybrid'])
        elif intent=='history':
            st.dataframe(engine_table([f['first'],f['latest']]),hide_index=True,width='stretch')
            st.caption('First and latest observed cycles; use Engine analysis for the full trajectory.')
        elif intent=='ranking':
            st.dataframe(pd.DataFrame(f['engines']),hide_index=True,width='stretch')
        elif intent=='fleet':
            for col,label,val in zip(st.columns(3),('Engines','Mean RUL (cycles)','Mean health / 100'),(f['engines'],f'{f["mean_rul"]:.2f}',f'{f["mean_health"]:.2f}')):
                col.metric(label,val)
        with st.expander('Raw computed facts'): st.json(f)
    elif status=='evidence_only':
        st.caption('Conservative evidence-backed answer · curated rules, not generative validation')
        st.text(r['narrative'])
    elif status in ('clarify','unknown','blocked'):
        st.warning(f'{status.capitalize()}: {r["narrative"]}')
    else:
        st.warning('No verified technical answer available. Generated or failed output is not treated as evidence.')
    if r['sources']:
        label='Retrieved passages (not verified answers)' if status!='evidence_only' else 'Retrieved sources · citation numbers match answer'
        with st.expander(label):
            for i,s in enumerate(r['sources'],1):
                st.text(f'[{i}] {s["source"]}:{s["start_line"]}–{s["end_line"]}')
                st.text(s['text'])
    st.caption(r['limitation'])


def render(client):
    import streamlit as st
    st.title('AI Copilot')
    st.caption('FD001 / ENGINEERING KNOWLEDGE AND COMPUTED FACTS')
    st.warning('Research demonstration using fixed simulated histories. Not live telemetry or certified maintenance guidance.')
    state=st.session_state
    if 'dashboard_conversation' not in state or state['dashboard_conversation'].origin!=client.base_url:
        state['dashboard_conversation']=Conversation(client.base_url)
    chat=state['dashboard_conversation']
    with st.sidebar:
        st.header('Conversation')
        st.code(client.base_url,language=None)
        st.caption('Server memory expires after 30 minutes of inactivity and may be evicted. Browser transcript retains the latest 50 turns; this is not durable storage.')
        if st.button('Reset conversation (server + browser)',key='copilot_reset',width='stretch'):
            try: chat.reset(client);st.success('Conversation reset.')
            except DashboardError as exc: st.error(str(exc))
        if st.button('Start new chat (discard browser history)',key='copilot_new',width='stretch'):
            # Explicit abandonment; old server state expires by server policy.
            chat=Conversation(client.base_url);state['dashboard_conversation']=chat
            st.caption('New chat. Old server session, if present, will expire.')
        if chat.turns:
            st.download_button('Download conversation JSON',chat.export(),'fd001_conversation.json','application/json',key='copilot_download')
    if chat.needs_reset:
        st.warning('Conversation state is uncertain or expired. Reset or start a new chat before continuing. No automatic retry was made.')
    prompt=None
    if not chat.turns:
        st.subheader('Try an engineering question')
        for i,q in enumerate(SUGGESTIONS):
            if st.button(q,key=f'copilot_suggestion_{i}',disabled=chat.needs_reset): prompt=q
    for i,turn in enumerate(chat.turns):
        with st.chat_message('user'): st.text(turn['question'])
        with st.chat_message('assistant'): render_response(st,turn['response'],f'copilot_turn_{i}')
    typed=st.chat_input('Ask about the FD001 engines…',max_chars=1000,disabled=chat.needs_reset,key='copilot_question')
    prompt=typed if typed else prompt
    if prompt:
        with st.chat_message('user'): st.text(prompt)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Retrieving verified facts or engineering evidence…'):
                    response=chat.send(client,prompt)
                # Re-render with one stable message per turn and updated controls.
                st.rerun()
            except DashboardError as exc:
                st.error(str(exc))
                if chat.needs_reset: st.info('Reset or start a new chat before sending another question.')
