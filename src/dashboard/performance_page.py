"""Historical evaluation page, separate from observed-history inference."""
from .client import DashboardError
from .performance import load_benchmark,comparison_chart,prediction_chart,SCOPES,MODELS


def render(client):
    import streamlit as st
    st.title('Model performance')
    st.caption('OFFICIAL FD001 TEST BENCHMARK / SAVED ENDPOINT PREDICTIONS')
    st.warning('Retrospective evaluation on 100 simulated test engines. Actual RUL labels here are evaluation-only, never inputs to the Copilot or live predictions. This is not prospective validation or certification.')
    try: p,metrics=load_benchmark()
    except DashboardError as exc: st.error(str(exc));return
    st.success('Saved prediction metrics reproduced and matched to the official comparison report.')
    scope=st.selectbox('Evaluation scope',SCOPES,format_func=lambda s:{'Overall':'All 100 endpoints','RUL<=25':'Critical: actual RUL ≤ 25','RUL<=50':'Near failure: actual RUL ≤ 50'}[s])
    f=metrics[metrics.Scope==scope];h=f[f.Model=='Hybrid_Ensemble'].iloc[0]
    for col,label,value in zip(st.columns(4),('Hybrid MAE','Hybrid RMSE','Hybrid NASA score','Evaluated engines'),(f'{h.MAE:.2f}',f'{h.RMSE:.2f}',f'{h.NASA_Score:.2f}',int(h.Number_of_Predictions))): col.metric(label,value,border=True)
    st.caption('MAE and RMSE are in cycles; the NASA score is an asymmetric aggregate penalty, lower is better. R² may be negative for narrow RUL scopes.')
    st.plotly_chart(comparison_chart(metrics,scope),width='stretch',key='performance_comparison',config={'displaylogo':False})
    st.dataframe(f.drop(columns='Scope'),hide_index=True,width='stretch')
    st.caption('Positive bias and late-prediction rate indicate RUL overestimation; the hybrid is not uniformly best across all scopes.')
    model=st.selectbox('Predicted vs actual model',list(MODELS))
    selected=p if scope=='Overall' else p[p.Actual_RUL<=int(scope.split('<=')[1])]
    st.plotly_chart(prediction_chart(selected,model),width='stretch',key='performance_predictions',config={'displaylogo':False})
    st.download_button('Download reproduced metrics CSV',metrics.to_csv(index=False),'fd001_benchmark_metrics.csv','text/csv')
    st.subheader('Architecture and model configuration')
    st.text('Observed histories → XGBoost + LSTM → hybrid RUL → U2 intervals / anomaly detection → H6 health → R2 risk → P1 ranking → FastAPI → Streamlit')
    st.caption('The Copilot routes numerical queries to deterministic tools and technical queries to local retrieval and curated evidence rules. Qwen3 8B was evaluated experimentally; the default chat does not rely on validated generative RAG.')
    if st.button('Read active backend configuration'):
        try: st.json(client.models())
        except DashboardError as exc: st.error(str(exc))
    st.caption('Active configuration is informational, not proof of benchmark artifact identity. FD002–FD004, independent calibration, production security and scaler compatibility remain outside this verified prototype.')
