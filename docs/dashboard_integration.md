# Integrated application (Phase 5, Batch 4)

The dashboard has four pages: Fleet overview, Engine analysis, AI Copilot, and Model performance. Inference remains in FastAPI. Streamlit accesses it through `ApiClient`; the performance page separately reads historical official test reports. Actual RUL labels are evaluation-only, not sent to chat or the inference service.

## Start locally

From the repository root with the existing virtual environment and trained FD001 artifacts available:

1. Ensure Ollama is running for embedding retrieval (`nomic-embed-text`).
2. Terminal 1: `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`
3. Terminal 2: `python -m src.dashboard.integration_smoke` then `python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501`
4. Open http://127.0.0.1:8501. Use the sidebar to navigate.

The default API origin is `http://127.0.0.1:8000`; `ENGINE_API_URL` can override it for a trusted local deployment. No new dependencies. Swagger: http://127.0.0.1:8000/docs.

## Chat state

The frontend retains at most 50 question/response pairs in the current browser session. The backend maintains separate session IDs, 30-minute inactivity expiry and a 64-session limit. Server context and browser transcript are not the same thing. Reset requests clear backend focus and the transcript; an expired session can be discarded. Start new chat abandons the old server session, which will expire or be evicted. Export omits the session ID. Browser reload/disconnection can lose session state; no durable storage or authentication. Failed/malformed POST responses are never automatically retried: reset or start new chat before continuing. Switching pages retains state while the Streamlit session remains alive. Chat responses are validated for shape and key numeric bounds, not independently re-inferred. Retrieved content is rendered as text, never executable HTML. Unknown responses may contain irrelevant retrieved passages, clearly labeled as such. The default technical answering uses five curated rules and exact source/anchor checks, not validated LLM-generated RAG.

## Performance page

Loads `reports/FD001/official_test/predictions.csv` and `model_comparison.csv`, validates 100 unique engine endpoints and hybrid fusion, recomputes all eight metrics for each of three models and three scopes. Compares saved values at relative and absolute tolerance 1e-6 to allow CSV rounding. Historical report is not a fresh inference benchmark. Overall hybrid MAE/RMSE approximately 12.64/18.57 cycles; bias +7.51 cycles; 65% late prediction rate. The LSTM has lower critical-scope RMSE. Actual RUL is used only here for evaluation. No new tuning or independent validation. Active configuration is not artifact provenance.

## Validation

`python -m pytest tests/test_dashboard_batch4.py -v` exercises real API routes with synthetic inference, chat state, response validation, and actual saved benchmark arithmetic/charts. `python -m src.dashboard.integration_smoke` runs 15 live checks and writes `reports/FD001/dashboard/integration_smoke.json`. Run `python -m pytest tests/ -q` afterward. Browser checks: navigate all pages, assess engine 81 and ask a follow-up, compare with 34 and clarify ambiguity, request evidence and inspect sources, verify unsupported/blocked input, export, reset, switch pages and return, inspect overall/critical/near-failure benchmark scopes. Verify no stale engine focus after reset.

The packaging environment did not have Streamlit or live trained model artifacts; UI rendering and live smoke tests must be executed locally. This is a localhost-only research prototype; no production authentication, multi-worker support, or comprehensive prompt-injection defense. Scaler migration, independent calibration, boundary-aware chunking, broader Copilot evaluation, validated generative RAG and consolidated documentation remain pending.
