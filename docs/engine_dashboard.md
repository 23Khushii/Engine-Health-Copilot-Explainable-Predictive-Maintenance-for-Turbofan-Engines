# Individual engine analysis dashboard

Phase 5, Batch 3 extends `dashboard.py` with a sidebar navigation choice: Fleet overview or Engine analysis. Existing fleet UI and backend models are retained. No additional packages are required beyond the installed FastAPI, Uvicorn, Streamlit and Plotly dependencies.

## Running locally

From the repository root, with the project virtual environment activated, run in terminal 1:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2:

```powershell
python -m src.dashboard.engine_smoke
python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501. Select Engine analysis in the sidebar. The selector is derived from the validated fleet response (capacity zero), preserving fleet-relative rank in the labels. Select engine 81, then load its SHAP explanation. Change to engine 34 and confirm that the previous explanation is cleared. Refresh requests a new snapshot. The current selected engine's assessment, history and optional explanation are retained in the browser session until selection/URL changes or refresh. This is not a live telemetry stream. No model inference is performed by the frontend.

## Views and API contracts

- `GET /health` and `GET /api/v1/fleet?capacity=0`: backend liveness and engine selector.
- `GET /api/v1/engines/{id}`: latest RUL, interval, health, anomaly, risk and model estimates.
- `GET /api/v1/engines/{id}/history`: all observed cycles in order; hybrid and individual RUL curves, empirical interval band, health bands, anomaly threshold and alert markers, risk trajectories.
- `GET /api/v1/engines/{id}/explain`: on-demand raw feature and signed sensor-group SHAP charts, weighted hybrid waterfall and full attribution table.
- Download assessment JSON, full observed-history CSV and explanation JSON.

The frontend validates numeric finiteness, score bounds, category and anomaly flag consistency, frozen configuration, fusion, interval width and contiguous engine/cycle identity. History and latest assessment must agree within absolute tolerance 0.001 for numeric fields and exactly for keys/categories/flags. The full raw SHAP sum, sensor aggregation, 55% weighted feature contributions, clipping and LSTM output must reconcile. The waterfall includes all omitted features as a signed sum. These checks establish consistency of the API outputs, not model accuracy or independent validation. The fixed FD001 test histories are simulated observations. Risk scores are heuristic indices, uncertainty intervals lack formal coverage guarantees, health is not a physical measurement, and SHAP does not establish physical causation. No LSTM feature attribution is claimed. A failure to load or validate an assessment is displayed explicitly; an explanation failure does not replace the engine history with fabricated data.

## Verification

`python -m pytest tests/test_dashboard_batch3.py -v` exercises 43 cases including synthetic API integration, invalid payloads, numerical reconciliation, chart serialization and exports. Combined Batch 1 API and Batch 2/3 dashboard tests: 96 passed in the packaging environment. The uploaded saved fleet report's 100 individual assessment rows passed the validator; the exported review CSV agreed with the report apart from the review capacity flag (100 instead of 20). No trained model execution or Streamlit browser run occurred in the packaging environment (Streamlit unavailable; Plotly 6.5.2 versus local 7.2.0). Full local regression and browser verification are required.

The live smoke script checks engine selection, assessment/history/plots/export for engines 81, 34 and 1, explanation for engine 81, and invalid engine 999. It compares recorded FD001 endpoints with absolute tolerance 0.001 and writes `reports/FD001/dashboard/engine_smoke.json`. These are six regression checks, not independent model evaluation. Expected local cumulative test count: 1274 if all previous tests are unchanged.
