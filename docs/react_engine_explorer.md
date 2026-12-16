# React Engine Explorer (Phase 6.2)

Extract the patch into the repository root. No Python files or npm dependencies change. Keep the existing Streamlit frontend. Run `npm test` and `npm run build` from `frontend`, then run Vite and the existing FastAPI server.

Engine Explorer calls `/api/v1/engines/{id}`, `/history` and (on demand) `/explain`. The selector uses the current validated fleet snapshot. Selecting an asset in Mission Control opens its full assessment. All four SVG charts support inspecting an observed cycle with a slider and a full/last-30-cycle history window. JSON and CSV downloads contain the assessment and complete history, independent of the displayed window. No predictions are generated in the browser.

Runtime validation covers all 27 assessment fields, contiguous history, latest/history consistency (absolute tolerance 0.001), and full SHAP and hybrid reconciliation including signed sensor aggregation. Requests time out after 120 seconds and are aborted on page exit or selection change. The diagram is a generic schematic, not a depiction of an identified manufacturer/model. Real-world sensor labels and raw sensor data will be implemented separately after source verification. All data remains simulated FD001 research data; risk scores are not probabilities and empirical intervals are not guarantees.

Verification: 43 Node tests passed (16 existing + 27 new), all 125 rows in the supplied Engine 38 export passed snapshot validation, and TSX transpilation reported no syntax diagnostics. Full React type checking, Vite production build, browser interaction and live endpoint verification require the user's installed dependencies and model artifacts. No additional dependencies were installed in the packaging environment.
