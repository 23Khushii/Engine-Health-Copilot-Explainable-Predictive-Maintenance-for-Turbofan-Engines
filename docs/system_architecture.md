# AERON system architecture

## Data and inference

FD001 is a simulated run-to-failure dataset. Causal engineered features feed XGBoost; a 75-cycle sequence of varying sensors feeds the LSTM. Fixed 55:45 fusion combines outputs. Isolation Forest compares recorded histories with a learned early-life reference. U2 groups residual margins by predicted RUL; H6 synthesizes a condition index; R2 expresses multi-horizon heuristic urgency; P1 orders assets by conservative RUL bounds. Review capacity is a shortlist size, not a constrained maintenance schedule. Model configuration is fixed in inference. Official test labels are used for saved evaluation, not live predictions.

## Application boundaries

```mermaid
flowchart LR
  Browser[React UI] -->|Same-origin /api| Proxy[Vite dev or Nginx]
  Proxy --> API[Single-worker FastAPI]
  API --> Engine[Health intelligence]
  Engine --> Data[(Read-only data and models)]
  API --> Copilot[Session and tool routing]
  Copilot --> Engine
  Copilot --> Vector[(ChromaDB)]
  Vector --> Ollama[Host Ollama embeddings]
  Copilot -->|Optional evidence selection| Ollama
  API --> DB[(SQLite report snapshots)]
  Browser --> Guide[Local Dashboard Guide]
```

- FastAPI lazily loads intelligence, caches the fixed fleet and serializes inference. Session IDs are ephemeral, bounded and expire. It is not multi-tenant.
- Engineering Copilot uses deterministic engine calculations and constrained documented answers. Optional Qwen3 selects a quoted supporting passage; provenance is not entailment.
- Dashboard Guide is independent, page-aware curated help with no prediction or mutation tools.
- Reports are backend-derived snapshots with editable titles. Browser print-to-PDF is not a server-generated PDF artifact.
- Benchmark read path recomputes metrics from saved official predictions. No fresh inference or prospective validation occurs on that page.
- Docker packages code and dependencies; model and raw data mount read-only from host. Named volumes retain reports and vector index. Native and Docker persistence are separate. Nginx publishes `127.0.0.1:8080` and proxies to `backend:8000` on the Compose network. FastAPI additionally publishes `127.0.0.1:8001` for local health checks and API inspection.

## Validation and limitations

The hybrid has lower overall saved official RMSE than either component but 65% overestimation and +7.51 cycle bias. Short-horizon urgency scores are heuristic, and SHAP only attributes XGBoost inputs. No physical fault labels establish anomaly-detection accuracy. No safety certification, real telemetry, authorization, audit trail, public deployment or reliability SLA is implied. See individual model cards for detailed assumptions and evaluation.
