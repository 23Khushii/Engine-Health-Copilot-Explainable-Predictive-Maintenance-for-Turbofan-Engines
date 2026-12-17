# Local deployment and reproducibility

## Scope and prerequisites

The app is a single-user research prototype; no authentication, TLS, authorization, rate limiting or public hosting setup is included. Keep all services loopback-bound. Use Python 3.10 and Node 22.12+ (Node 22 recommended). Docker Desktop with Linux containers is optional. The original Windows environment snapshot is preserved as UTF-8 `requirements.txt`. Do not install it blindly on Linux: it contains platform-specific and notebook packages. `requirements-runtime.txt` and `requirements-dev.txt` pin direct dependencies to the supplied environment; `requirements-lstm-cpu.txt` uses the CPU wheel index. These are not a fully resolved cross-platform lockfile. The npm lockfile is used with `npm ci`. Fresh dependency resolution and image builds need network access and compatible wheels. No model retraining is necessary to deploy an existing verified artifact set.

## Artifact restoration

Obtain raw files from the NASA C-MAPSS dataset and restore the exact frozen artifacts from your trusted training environment. Do not download arbitrary joblib/pickle artifacts. The original preprocessing.joblib is required even if a portable JSON scaler exists (its hash is checked).

```text
 data/raw/test_FD001.txt
 models/FD001/final_xgboost/xgboost_model.json
 models/FD001/final_xgboost/model_metadata.json
 models/FD001/final_xgboost/preprocessing/scaler.joblib
 models/FD001/final_xgboost/preprocessing/preprocessing_config.json
 models/FD001/final_lstm/lstm_model.pt
 models/FD001/final_lstm/model_metadata.json
 models/FD001/final_lstm/preprocessing.joblib
 models/FD001/final_lstm/preprocessing.json   (optional, after verified migration)
 models/FD001/final_anomaly/anomaly_model.joblib
 models/FD001/final_anomaly/model_metadata.json
```

Training and full reproduction additionally require `data/raw/train_FD001.txt`, `data/raw/RUL_FD001.txt` and experiment dependencies. Existing committed reports/configs contain the frozen calibration, official prediction references and knowledge chunks. A file hash manifest describes local files; it does not certify their authenticity or numerical parity.

```powershell
python scripts/deployment_preflight.py --manifest .aeron/artifact_manifest.json
python -m scripts.verify_local_predictions
```

For benchmark-only checks, `python scripts/deployment_preflight.py --benchmark-only` does not need the raw dataset or weights. The `/api/v1/benchmark` endpoint also reads saved results without loading models, but the fleet-oriented application may still require inference at startup. There is no bundled demo fallback.

## Native Windows development

Use the existing working virtual environment first. Run Python commands from the root and npm commands from `frontend`. For a clean environment follow the README; do not upgrade the verified environment in place. If npm attempts to spawn a Java directory, set only the current PowerShell session:

```powershell
$env:ComSpec = "$env:SystemRoot\System32\cmd.exe"
$env:npm_config_script_shell = $env:ComSpec
```

Run `ollama list`; if missing, pull `nomic-embed-text` and optionally `qwen3:8b`. Ollama embeddings are needed even with `AERON_LLM_EVIDENCE=0` for knowledge retrieval. Enable Qwen evidence selection with `$env:AERON_LLM_EVIDENCE = "1"` before launching FastAPI. `AERON_OLLAMA_URL` defaults to `http://127.0.0.1:11434` in native execution. Only set it to a trusted service you control. Native local reports reside in `.aeron/reports.sqlite3`.

## Docker on Windows

The Docker backend publishes host port 8001 (container port 8000), while the frontend publishes host port 8080. Ensure those two host ports are free. Native FastAPI on 8000 does not conflict with this mapping, but the native Vite proxy still expects port 8000. Do not stop unrelated projects or terminate Docker Desktop/WSL networking processes to free ports. Start Docker Desktop, confirm `docker version` and `docker compose version`. Start Ollama on the host and confirm it has the required models. The Compose backend uses `http://host.docker.internal:11434`. On Linux or a host with different networking, set `AERON_OLLAMA_URL` in `.env` to a reachable trusted endpoint. If the host service is loopback-only and unreachable from Docker, use native execution or configure a restricted host interface/firewall; do not expose Ollama publicly or blindly bind it to all interfaces.

```powershell
docker compose config --quiet
docker compose build
docker compose up -d
docker compose ps
docker compose logs --tail=100 backend
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8001/api/v1/benchmark | Select-Object dataset,research_only
```

UI at `http://127.0.0.1:8080`, API docs at `http://127.0.0.1:8001/docs`. The backend healthcheck measures liveness only. Verify actual inference by opening TF-038, checking 56.39 predicted cycles, and generating a report. To check the mounted files from the container, run `docker compose exec backend python scripts/deployment_preflight.py`. The containers run one API worker and bind only local host ports. The backend uses non-root UID 10001; the data/model folders must be readable by that UID. Docker-managed named volumes store reports and Chroma index independently of your native files. Existing native reports are not automatically imported. Restart the stack and confirm saved reports persist. `docker compose down` stops/removes containers but preserves named volumes. Avoid `docker compose down -v` unless you intend to delete stored reports and the index. To back up the DB, stop the backend first, then use `docker compose cp` while a stopped backend container exists (or export the named volume); native database files are separate. For host-port conflicts choose a different local published port and update smoke test URLs as needed.

## Acceptance gates

1. Full local Python regression and frontend build; record actual counts, failures and warnings.
2. Run `python -m src.preprocessing.migrate_lstm_scaler` if not already done; preserve original artifact and require parity.
3. Regenerate knowledge using `python -m src.copilot.ingestion`, then run `python -m src.copilot.retrieval_evaluation`. Rebuild the Docker image after changing committed chunks.
4. With Docker running, use `python -m src.api.smoke --port 8001`. The current `src.api.report_smoke` and `src.copilot.evaluation.phase67` scripts assume native port 8000; run those only when AERON itself owns that port (not an unrelated service), or add a configurable base URL in a later update. Report failures transparently. Live evaluation output: `reports/FD001/copilot/phase67_live.json`.
5. Verify all pages, report persistence and engineering assistant evidence; confirm Docker clean build on a networked machine.
6. Check GitHub Actions. The workflow runs artifact-independent API, deployment, Copilot, portability and metric tests plus npm tests/build. Manually dispatch Docker build job. It does not deploy to public hosting or validate trained-model inference.

## Verification status at packaging

120 targeted Python tests and 135 frontend data tests passed in the packaging environment. Saved benchmark revalidation passed (100 endpoints, nine metric rows). The full artifact preflight correctly reported ten absent required files. The complete React build, networked dependency install, Docker build and GitHub Actions run have not been verified here. The supplied source archive did not contain raw data, model artifacts, a verified portable scaler file or the 100-prompt live evaluation output. Full regression and local migration status are not independently confirmed.

## Local verification update — 17 December 2026

- Full native Python regression: 1,385 passed; 32 warnings (31 Optuna experimental warnings and one FastAPI telemetry deprecation). No broken requirements reported.
- GitHub Actions commit `5662162`: frontend and backend jobs passed; optional Docker image build skipped. Verify subsequent commit runs separately.
- Docker Desktop: both images built, backend healthy on 8001, frontend running on 8080. All required mounted files passed preflight; saved benchmark contains 100 endpoints and nine metric rows. Fleet summary matched native values at displayed precision.
- Runtime fixes: upgrade pip inside the backend image, allow PyPI for CPU PyTorch dependency resolution, and include the pinned Optuna runtime dependency because XGBoost inference imports training utilities.
- All 11 manual Docker module checks were reported complete. The portable scaler file is present; the migration parity output and 100-prompt evaluation report have not been supplied for independent review. Full containerized numerical parity is not established by matching rounded fleet statistics.
- No public deployment, production authentication or aviation certification is claimed.
