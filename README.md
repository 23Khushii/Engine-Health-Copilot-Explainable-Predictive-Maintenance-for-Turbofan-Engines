# AERON | Engine Health Copilot

**Explainable predictive maintenance for simulated aircraft turbofan engines**

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue) ![React TypeScript](https://img.shields.io/badge/React-TypeScript-149eca) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688) ![Dataset](https://img.shields.io/badge/Dataset-C--MAPSS%20FD001-orange)

AERON combines time-series machine learning, model attribution, empirical uncertainty, fleet review prioritization and a domain-specific engineering assistant in a local aerospace research application. It operates on the NASA C-MAPSS FD001 **simulated** turbofan dataset (100 training engines, 100 test engines, 21 sensor channels).

> Research prototype only. Not live aircraft telemetry, physical failure diagnosis, certified maintenance guidance or an operational safety system.

![Mission Control screenshot](docs/images/mission-control.webp)

*Development screenshot from before the aviation photography update.*

## What it does

| Workspace | Capability |
| --- | --- |
| Mission Control | Fleet condition and urgency summary, review allocation |
| Engine Explorer | Per-engine assessment, degradation history, empirical RUL interval and TreeSHAP attribution |
| Sensor Monitoring | 21 recorded channels, component schematic, trends and recorded-cycle playback |
| Maintenance Planning | Conservative RUL ranking and capacity-based review queue |
| Engineering Copilot | Contextual numerical tool responses, documented technical answers and optional local Qwen3 evidence selection |
| Report Centre | SQLite-backed report snapshots, previews, CSV/JSON exports and browser print-to-PDF |
| Model Intelligence | Revalidated official saved metrics and actual-versus-predicted RUL |
| Dashboard Guide | Independent page-aware interface assistance |
| Project & Team | Developer credit, aviation reference photography and explicitly fictional operations roster |

## Model performance

Saved official FD001 test results, one observed endpoint per engine. Lower MAE, RMSE and NASA score are better.

| Model | MAE (cycles) | RMSE (cycles) | R² | NASA score | RMSE at actual RUL ≤ 25 (19 engines) |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 13.72 | 19.61 | 0.7773 | 1788.39 | 5.92 |
| LSTM | 14.76 | 21.07 | 0.7430 | 3437.66 | **4.70** |
| Hybrid (55:45) | **12.64** | **18.57** | **0.8002** | **1420.19** | 4.90 |

The frozen hybrid improves overall RMSE by 5.3% relative to XGBoost and 11.8% relative to LSTM. It does not win every scope. The hybrid overestimates RUL at 65% of endpoints (mean bias +7.51 cycles); that is an important safety-relevant limitation. Model selection used engine-grouped development evaluation, followed by evaluation on the official test endpoints. These previously evaluated endpoints are not a new prospective validation cohort.

[Saved predictions](reports/FD001/official_test/predictions.csv) · [Metric table](reports/FD001/official_test/model_comparison.csv) · [Hybrid model card](docs/hybrid_model_card.md)

![Model Intelligence screenshot](docs/images/model-intelligence.webp)

## Architecture

```mermaid
flowchart TD
    A[FD001 observed histories] --> B[Validated causal preprocessing]
    B --> X[XGBoost engineered features]
    B --> L[LSTM 75-cycle sequences]
    B --> I[Isolation Forest]
    X --> H[55:45 RUL fusion]
    L --> H
    X --> S[TreeSHAP attribution]
    H --> U[Empirical residual intervals]
    U --> C[Health index and urgency scores]
    I --> C
    C --> P[Conservative fleet review ranking]
    H --> API[FastAPI]
    S --> API
    P --> API
    D[Approved model cards] --> R[ChromaDB retrieval]
    O[Local Ollama embeddings] --> R
    R --> K[Constrained Engineering Copilot]
    API --> K
    K --> UI[React and TypeScript]
    API --> UI
    API --> Q[SQLite report snapshots]
    Q --> UI
```

See [architecture and boundaries](docs/system_architecture.md) and [unified intelligence](docs/unified_intelligence_architecture.md). The LLM does not generate verified numerical predictions; SHAP describes XGBoost feature contributions, not causal component failures. Risk indices are not calibrated failure probabilities. The empirical intervals have no formal coverage guarantee.

## Quick start

**A fresh clone does not contain the raw dataset or trained weights.** Saved benchmark metrics can be checked independently, but live fleet inference requires trusted local artifacts. See the [deployment guide](docs/deployment.md) for exact file paths, prerequisites and Docker instructions.

```bash
git clone https://github.com/23Khushii/Engine-Health-Copilot-Explainable-Predictive-Maintenance-for-Turbofan-Engines.git engine-health-copilot
cd engine-health-copilot
python -m venv .venv
```

Activate the environment (`.\.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` on Linux/macOS), then:

```bash
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://pypi.org/simple -r requirements-lstm-cpu.txt
python -m pip install -r requirements-dev.txt
python -m pip check
python scripts/deployment_preflight.py --benchmark-only
```

After restoring the exact required dataset and artifacts from a trusted source:

```bash
python scripts/deployment_preflight.py
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal (Node.js 22.12+):

```bash
cd frontend
npm ci
npm test
npm run build
npm run dev
```

The native Vite proxy expects port 8000. If another project already uses that port, use the Docker configuration below rather than stopping an unrelated service.

Open http://127.0.0.1:5173. API documentation: http://127.0.0.1:8000/docs. For document retrieval, run Ollama locally with `nomic-embed-text`; `qwen3:8b` is optional for evidence selection. The original Streamlit prototype is retained (`python -m streamlit run dashboard.py`).

## Docker (local research environment)

Restore the artifacts and start Ollama on the host first. From the repository root:

```bash
python scripts/deployment_preflight.py
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Open http://127.0.0.1:8080. API health: http://127.0.0.1:8001/health. API docs: http://127.0.0.1:8001/docs. The backend listens on port 8000 inside its container and publishes host port 8001. Data and model mounts are read-only; Docker volumes retain reports and the retrieval index. No model weights are baked into the images. See [deployment guide](docs/deployment.md) for connectivity, backup, validation and shutdown. Both application images have been built and run locally on Windows Docker Desktop. Mounted artifact preflight and fleet inference succeeded, and all 11 manual module checks were reported complete. This is a local deployment, not a public hosted service.

## Evaluation and reproducibility

**Local verification (17 December 2026):** 1,385 Python tests passed (32 non-blocking warnings), `pip check` reported no broken requirements, and the Docker fleet summary matched the native application to displayed precision. GitHub Actions frontend and backend jobs succeeded for commit `5662162`; the optional Docker build job was skipped in that push-triggered run. A fresh checkout still requires trusted model artifacts for live inference.

- Engine-disjoint development splits and five-fold model comparison; causal rolling features and train-only fitting.
- Frozen XGBoost/LSTM fusion, Isolation Forest, empirical residual intervals, health scoring and heuristic urgency ranking.
- Saved benchmark revalidation, numerical parity scripts, backend contract tests and frontend data tests.
- Scripted 100-prompt Copilot evaluation; not a semantic entailment or independent generalization benchmark.

```bash
python -m pytest tests/ -q
python -m scripts.verify_local_predictions
```

Full regression and live inference need the corresponding dependencies/artifacts. The CI workflow runs a targeted artifact-independent test suite plus the frontend build; manual Docker image build is available through workflow dispatch. No automatic public deployment is configured. The full live 100-prompt Copilot evaluation result and scaler migration parity report have not been confirmed in the release evidence.

## Project layout

```text
frontend/       React UI and TypeScript tests
src/            preprocessing, ML, intelligence, Copilot, API, Streamlit
configs/        frozen model and experiment configurations
notebooks/      exploration and model development
reports/FD001/  saved experiments and evaluation evidence
scripts/        parity verification and deployment preflight
deploy/         Dockerfiles and reverse proxy configuration
tests/          Python unit and integration tests
docs/           model cards, architecture, deployment and evaluation notes
```

## Further reading

[Development history](docs/development_history.md) · [XGBoost](docs/xgboost_model_card.md) · [LSTM](docs/lstm_model_card.md) · [Uncertainty](docs/uncertainty_model_card.md) · [Failure risk](docs/failure_risk_model_card.md) · [Copilot](docs/react_engineering_copilot.md) · [Phase 6 finalization](docs/phase67_finalization.md)

Dataset: [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Dataset and model artifacts are not redistributed in this repository; review their terms and provenance before sharing. No software license is added by this deployment update.

**Author:** Khushi Sahu · [GitHub](https://github.com/23Khushii)
