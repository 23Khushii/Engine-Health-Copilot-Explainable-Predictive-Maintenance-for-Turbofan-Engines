"""Run from repository root: python -m streamlit run dashboard.py."""
import streamlit as st

from src.dashboard.client import ApiClient, DashboardError
from src.dashboard.fleet_page import render as render_fleet
from src.dashboard.engine_page import render as render_engine
from src.dashboard.copilot_page import render as render_copilot
from src.dashboard.performance_page import render as render_performance

st.set_page_config(page_title='Engine Health Copilot', page_icon='✈', layout='wide', initial_sidebar_state='expanded')

try:
    client = ApiClient()
except DashboardError as exc:
    st.error(str(exc))
    st.stop()
page = st.sidebar.radio("Navigation", ["Fleet overview", "Engine analysis", "AI Copilot", "Model performance"], key="dashboard_page")
if page == "Fleet overview":
    render_fleet(client)
elif page == "Engine analysis":
    render_engine(client)
elif page == "AI Copilot":
    render_copilot(client)
else:
    render_performance(client)
