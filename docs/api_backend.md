# Phase 5 — Local FastAPI backend

The API wraps the existing frozen FD001 intelligence chain and conservative Copilot. All predictions use observed simulated test histories, never actual RUL labels or live aircraft telemetry. No training or model changes are included. Not certified maintenance guidance.

## Run locally

From the repository root in the activated virtual environment, run `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`. Use a single worker; do not expose the server publicly. Swagger UI: http://127.0.0.1:8000/docs (browser may need internet to load Swagger assets). Raw OpenAPI: http://127.0.0.1:8000/openapi.json. `/health` is liveness only, not model readiness. In a second terminal run `python -m src.api.smoke` with Ollama running and the local model artifacts, raw data and knowledge chunks present. This executes 13 live regression checks and saves `reports/FD001/api/smoke.json`. `python -m pytest tests/test_api_batch1.py -v` runs 24 HTTP tests with synthetic inference and retrieval. They do not validate model accuracy.

## REST contracts

- GET `/health`: liveness, dataset/split and research status.
- GET `/api/v1/models`: frozen model configuration, not artifact integrity verification.
- GET `/api/v1/fleet?capacity=20`: report with `schema_version`, `configuration`, `summary`, `engines`, `limitations`. Capacity is optional, 0–100 and no larger than fleet size; omitting it omits selection flags and leaves capacity-related summary fields null.
- GET `/api/v1/fleet/summary`: summary only; same optional capacity.
- GET `/api/v1/fleet/priorities?capacity=5`: selected rows in P1 order, full-fleet summary and limitations. Default 20; capacity 0 returns no candidates.
- GET `/api/v1/engines/81`: existing assessment dictionary.
- GET `/api/v1/engines/81/history`: `engine_id`, `observations`, `history` list of historical assessment rows.
- GET `/api/v1/engines/81/explain`: existing complete explanation dictionary. SHAP is XGBoost-only and does not establish physical causes.
- POST `/api/v1/copilot/chat`: JSON `{"question":"Assess engine 81"}`. Returns `{"session_id":"<server UUID>","response":{...}}`. Send the returned session ID in later request bodies to preserve focus. Omit ID to create a new session. Strict knowledge mode uses curated rules and source checks, not unrestricted LLM generation.
- POST `/api/v1/copilot/reset`: JSON `{"session_id":"<server UUID>"}`; clears focus and turns for that session.

HTTP 422: invalid request or capacity; 404: absent engine or unknown/expired session; 503: local I/O dependency failure; 500: other unexpected internal failure. Copilot clarification, blocked and unknown answers are successful HTTP responses with explicit response status. The API does not claim that every missing dependency raises an I/O exception; some errors may be 500. Raw exception details remain in local logs. Top-level envelopes are typed; variable inference dictionaries retain the existing field names rather than impose a new full schema.

## Runtime and limitations

Lazy model loading and lazy retrieval keep startup lightweight. All service operations are serialized under a process lock because inference is not established thread-safe; an expensive call can block another request. The capacity-independent fleet result is cached for the lifetime of this fixed-data process; restart to reload data/models. Copilot calls still recompute predictions independently. Session IDs are random server-generated UUIDs; memory is isolated per ID, bounded to 64 sessions, 30-minute inactivity expiration and least-recently-used eviction; process restart loses memory. There is no authentication, HTTPS, durable storage, rate limiting or multi-worker synchronization. Treat session IDs as private. This is a loopback-only local demonstration, not a production deployment. Existing scaler mismatch, limited grounding, basic injection filtering, chunk boundaries and broader evaluation remain unresolved. No new dependencies are pinned here because the uploaded requirements already list FastAPI, Uvicorn, Pydantic and HTTPX.
