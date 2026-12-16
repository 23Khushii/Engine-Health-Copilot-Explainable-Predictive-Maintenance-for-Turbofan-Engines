# Fleet intelligence dashboard — Phase 5, Batch 2

## Purpose and scope

A read-only Streamlit frontend for the existing FastAPI service. It displays predicted health for the fixed observed NASA C-MAPSS FD001 test histories, not live telemetry. The frontend does not import, load, train, or run the ML models. There is no example-data fallback and no operational maintenance authorization.

## Run locally

From the repository root in the existing virtual environment:

```powershell
python -m pytest tests/test_dashboard_batch2.py -v
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Keep the API terminal open. In a second activated terminal:

```powershell
python -m src.dashboard.smoke
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. The default API origin is `http://127.0.0.1:8000`; override it via the `ENGINE_API_URL` environment variable if necessary. Keep both services local; this prototype has no authentication. The existing Streamlit, Plotly, pandas and requests dependencies are sufficient.

## Design

- `dashboard.py` is the application entrypoint. `src/dashboard/fleet_page.py` owns presentation, `client.py` owns HTTP requests, `fleet.py` owns data-contract validation, filters and CSV export, and `charts.py` owns Plotly figures.
- The only data endpoints used by the fleet page are `/health` (liveness) and `/api/v1/fleet?capacity=K` (complete fleet report with selection flags). A single report supplies metrics, charts, review queue and filtered table. Every Streamlit rerun requests the API again; backend fleet caching avoids repeated inference. Refresh is an API reread, not a retraining or cache invalidation operation.
- Full-fleet statistics are intentionally independent of exploration filters. P1 ranks and `Selected_For_Review` flags come from the backend, and filters never rerank engines. The capacity slider is 0–100 for the fixed FD001 fleet. The selected queue and immediate/urgent flags outside the queue are shown separately. Priority tier is not a guaranteed rank ordering.
- CSV exports retain the backend numerical precision (display formatting is not applied to exported values). The filtered CSV contains only visible filtered rows and displayed columns. Formula-like reason-code strings are escaped. Empty tables disable the corresponding download button.
- HTTP errors, missing/inconsistent data and connection timeouts show an explicit error and stop rendering predictions. No live telemetry or fallback numerical facts are invented. Liveness alone does not establish model readiness.

## Manual acceptance checks

1. Capacity 20: 100 engines, mean RUL about 83.03 cycles, mean health about 46.99, 15 immediate/urgent, 28 persistent anomaly alerts, and 20 review candidates. Expected top five: 81, 34, 76, 82, 35.
2. Capacity 5: five selected and ten immediate/urgent flags not selected. Capacity 0: empty queue and 15 immediate/urgent flags not selected. Capacity 100: all engines selected.
3. Filter to Immediate: seven engines; filter to engine 81: a single matching engine when no conflicting filter is active. Clear priority choices: no matching engines, without changing full-fleet metrics.
4. Download a filtered CSV; check the engine IDs and original ranks match the displayed table. Hover over scatter points and inspect the engine ID and RUL bounds.
5. Stop the API, click refresh, and confirm a clear connection error with no fabricated metrics. Restart the API and refresh to recover.

## Verification

Packaging environment: 29 new frontend data/HTTP/chart tests and 24 existing API tests passed (53 total); Python sources compiled. Tests use in-process FastAPI with synthetic intelligence, or fake HTTP failures, not actual trained-model inference. The uploaded 100-engine saved report was independently passed through frontend validation, CSV export and both chart constructors; counts and the top-five order matched. Streamlit was unavailable in the packaging environment, so browser rendering and widget interactions were not executed there. Plotly 6.5.2 and pandas 2.2.3 were used for those tests, rather than the user's installed versions. Run the four-capacity smoke script against the running real API and the manual browser checks locally, followed by the complete regression suite. The smoke script saves `reports/FD001/dashboard/fleet_smoke.json` and returns nonzero if a check fails. It is not a browser test.

Expected regression count: 1,231 (1,202 previous + 29 new). Actual local results remain to be measured.

## Limitations / remaining work

Individual engine history, feature attribution, and chat pages are scheduled for later frontend batches. The health index is not physical health, risk scores are not probabilities, empirical intervals have no formal coverage guarantee, and fleet selection is not a maintenance schedule. The underlying scaler serialization compatibility issue remains unresolved. Existing strict Copilot knowledge answers are rule-based; validated generative RAG remains outstanding. No changes were made to the prediction or API implementation in this package.
