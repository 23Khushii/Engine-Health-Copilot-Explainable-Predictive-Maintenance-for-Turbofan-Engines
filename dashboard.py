"""Run from repository root: python -m streamlit run dashboard.py."""
import streamlit as st

from src.dashboard.client import ApiClient, DashboardError
from src.dashboard.fleet_page import render as render_fleet
from src.dashboard.engine_page import render as render_engine

st.set_page_config(page_title='Engine Health Copilot', page_icon='✈', layout='wide', initial_sidebar_state='expanded')

try:
    client = ApiClient()
except DashboardError as exc:
    st.error(str(exc))
    st.stop()
page = st.sidebar.radio("Navigation", ["Fleet overview", "Engine analysis"], key="dashboard_page")
if page == "Fleet overview":
    render_fleet(client)
else:
    render_engine(client)
