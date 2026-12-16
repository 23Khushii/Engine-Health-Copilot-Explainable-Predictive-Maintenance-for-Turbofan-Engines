# Engine Health Copilot

### Explainable AI-Driven Predictive Maintenance for Turbofan Engines

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Tests](https://img.shields.io/badge/tests-1088%20passed-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS-orange)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Overview

Engine Health Copilot is an end-to-end AI-driven predictive
maintenance system designed to monitor turbofan engine health,
estimate Remaining Useful Life (RUL), detect anomalous operating
behavior, and generate explainable maintenance recommendations.

The project combines machine learning, deep learning, explainable
AI, and retrieval-augmented generation (RAG) to explore intelligent
condition-based maintenance for aerospace systems.

The system uses NASA's C-MAPSS simulated turbofan engine
degradation dataset.

## Problem Statement

Unexpected engine failures can result in operational disruptions,
increased maintenance costs, and safety risks.

Traditional scheduled maintenance may not fully account for
individual engine degradation patterns.

This project investigates how historical multivariate sensor data
can be used to:

- Estimate Remaining Useful Life.
- Identify abnormal engine behavior.
- Assess engine failure risk.
- Explain model predictions.
- Prioritize maintenance requirements.
- Generate evidence-grounded engine health reports.

## Proposed System Architecture

```mermaid
flowchart TD
    A[NASA C-MAPSS Sensor Data] --> B[Data Validation]
    B --> C[Preprocessing and Feature Engineering]
    C --> D[RUL Prediction]
    C --> E[Anomaly Detection]
    D --> F[Explainability and Uncertainty]
    E --> G[Engine Health Assessment]
    F --> G
    G --> H[RAG-Based AI Copilot]
    I[Technical Knowledge Base] --> H
    G --> J[FastAPI Backend]
    H --> J
    J --> K[Streamlit Dashboard]
```

The architecture represents the planned end-to-end system.
The preprocessing foundation, XGBoost, LSTM and hybrid RUL inference and Isolation Forest anomaly detection are implemented, along with TreeSHAP explainability. Uncertainty, RAG and application components remain planned.

## Dataset

NASA Commercial Modular Aero-Propulsion System Simulation
(C-MAPSS) dataset.

The dataset contains simulated run-to-failure trajectories
of turbofan engines under different operating conditions
and degradation modes.

| Subset | Training Engines | Test Engines | Operating Conditions | Fault Modes |
|--------|-----------------|--------------|----------------------|-------------|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |

Initial development focuses on FD001.

### FD001 Dataset Characteristics

- Training observations: 20,631
- Test observations: 13,096
- Training engines: 100
- Test engines: 100
- Operational settings: 3
- Sensor measurements: 21
- Original dataset columns: 26

Dataset source:
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

## Exploratory Data Analysis

The exploratory analysis investigates:

- Engine lifetime distributions.
- Individual sensor degradation trajectories.
- Cross-engine degradation behavior.
- Sensor correlation with Remaining Useful Life.
- Multicollinearity between sensor measurements.
- Constant and low-variance sensors.
- Linear and piecewise RUL targets.
- Rolling sensor statistics.

### Key Findings

- Six sensors were identified as constant in the full
  FD001 training dataset.
- Fifteen sensors exhibited non-constant behavior.
- Sensor 11 showed the strongest observed linear
  association with RUL.
- Several sensor measurements exhibited strong
  inter-sensor correlations.
- Rolling statistics reduced short-term sensor fluctuations.

| Sensor | Physical Parameter | Pearson Correlation with RUL |
|--------|--------------------|------------------------------|
| Sensor 11 | HPC outlet static pressure | -0.6962 |
| Sensor 4 | LPT outlet temperature | -0.6789 |
| Sensor 12 | Fuel flow to Ps30 ratio | +0.6720 |
| Sensor 7 | HPC outlet pressure | +0.6572 |
| Sensor 15 | Bypass ratio | -0.6427 |

These correlations are exploratory associations and do not
establish causal relationships.

## Preprocessing Pipeline

The reusable preprocessing pipeline implements:

- Dataset loading and schema validation.
- Engine-wise training and validation splitting.
- Training-only constant sensor identification.
- Remaining Useful Life label generation.
- Configurable piecewise RUL capping.
- Causal rolling mean features.
- Rolling standard deviation features.
- Cycle-to-cycle sensor differences.
- StandardScaler-based feature normalization.
- Preprocessing artifact serialization.
- Consistent inference-time transformations.

### Initial Configuration

| Parameter | Value |
|-----------|-------|
| Dataset subset | FD001 |
| Validation ratio | 20% |
| Random seed | 42 |
| Rolling window | 10 cycles |
| RUL cap | 125 cycles |

The initial configuration is retained for baseline reproduction. The selected XGBoost model uses F5 features and a 175-cycle cap.

### Data Leakage Prevention

- Training and validation engines are mutually exclusive.
- Rolling features use only current and historical observations.
- Sensor selection is fitted on training engines only.
- Normalization parameters are fitted on training data only.
- Engine identifiers and RUL labels are excluded from model inputs.
- The official test set is reserved for final benchmarking.

## Machine Learning Approach

Baselines, XGBoost, Optuna, LSTM, static hybrid fusion and Isolation Forest are implemented; remaining health intelligence and RAG remain planned.

| Component | Approach |
|-----------|----------|
| Baseline prediction | Statistical and regression baselines |
| RUL prediction | XGBoost |
| Sequential prediction | LSTM |
| Hyperparameter optimization | Optuna |
| Anomaly detection | Isolation Forest |
| Explainable AI | SHAP |
| Uncertainty estimation | Conformal prediction |
| Generative AI assistant | Ollama and RAG |

## Evaluation Strategy

Evaluation metrics include the following (uncertainty coverage is planned):

- Root Mean Squared Error (RMSE).
- Mean Absolute Error (MAE).
- NASA asymmetric scoring function.
- Prediction error distribution.
- Uncertainty interval coverage.
- Inference latency.

The NASA scoring function penalizes late failure predictions
more heavily than early predictions.

### XGBoost development results

Five-fold engine-group cross-validation on 80 development engines, with 400 retrospective evaluation points and uncapped evaluation labels:

| Configuration | RMSE (cycles) | MAE (cycles) | Critical RMSE (RUL <= 25) |
|---|---:|---:|---:|
| Initial features, cap 125 | 41.9137 | — | — |
| F5, cap 175 | 32.7873 | 21.1163 | 5.4439 |
| Selected refinement trial 31 | 32.3565 | 20.7661 | 5.4805 |

The selected configuration reduces development RMSE by 22.8% relative to the initial configuration under the same protocol. It uses 76 features, a 175-cycle cap and 1,235 trees in the final refit on all 100 training engines. These are model-selection results, not independent test-set performance. Official test metrics are reported below.

See [development methodology](docs/xgboost_development.md), [model card](docs/xgboost_model_card.md) and [testing report](docs/testing_report.md).

## Official FD001 test results

One final observed cycle per test engine (100 engines), with uncapped official labels. Both models were refitted on all 100 training engines; weights were frozen before evaluation.

| Model | RMSE | MAE | R² | NASA score | Critical RMSE (RUL ≤ 25) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 19.612500 | 13.722557 | 0.777256 | 1788.386830 | 5.924667 |
| LSTM | 21.068561 | 14.759810 | 0.742954 | 3437.655615 | 4.697820 |
| Hybrid | 18.572968 | 12.639610 | 0.800243 | 1420.194715 | 4.897013 |

The hybrid has positive mean error of 7.506 cycles and a 65% late-prediction rate. Critical results use only 19 engines; near-failure results use 33. Development selection reused 400 correlated retrospective points from 80 engines; it is not an independent estimate. Only FD001 has been evaluated. Cross-version scikit-learn deserialization reproduced the benchmark but is unsupported in general. This is a simulated-data research prototype, not a certified aviation maintenance system.

See [Phase 2 report](docs/phase2_final_report.md), [LSTM development](docs/lstm_development.md), [LSTM model card](docs/lstm_model_card.md) and [hybrid model card](docs/hybrid_model_card.md).

## Hybrid inference

```python
from src.models.hybrid_inference import HybridInferenceEngine
from src.preprocessing.data_loader import load_dataset

engine = HybridInferenceEngine()
history = load_dataset("FD001", "test")
print(engine.predict_latest(history))
```

Requires trusted local final model artifacts under `models/FD001/final_xgboost/` and `models/FD001/final_lstm/`, and `configs/hybrid_final.yaml`. Artifacts are not included in Git; a fresh clone alone cannot run inference. Use complete observed histories starting at cycle 1 with the original raw schema. `predict` returns historical predictions; `predict_latest` returns one row per engine; `predict_engine(history, engine_id)` returns the latest prediction for a selected engine. `Model_Disagreement` is an absolute difference, not calibrated uncertainty.

## Anomaly detection

Isolation Forest A3 uses 60 causal features from 15 sensors, 200 trees, the first 20 cycles as a reference proxy, a 99th-percentile threshold and five consecutive anomalous cycles for persistent alerts. Development evaluation on 80 engines: 0 early-life engines alerted, 80 late-life engines alerted, median first-alert RUL 45.5 cycles. These are degradation-stage proxies, not verified fault detection accuracy. Official anomaly test evaluation remains pending.

See [development report](docs/anomaly_detection_development.md) and [model card](docs/anomaly_detection_model_card.md).

## Explainability

TreeSHAP explains the raw XGBoost RUL prediction using 76 engineered features. Signed contributions are aggregated into 15 sensor groups plus engine age. The hybrid decomposition uses 55% XGBoost baseline, feature contributions and clipping adjustment, plus 45% LSTM output (not LSTM feature attribution).

Across 500 retrospective training-stage observations, engine age and sensor 4 rolling mean were the leading individual features (mean absolute SHAP 12.731 and 11.243 cycles). Maximum raw reconstruction error across these stages was 0.0005922 cycles; maximum hybrid reconciliation error across 100 final-cycle observations was 0.00004284 cycles. These are descriptive training explanations, not independent validation or causal diagnoses.

See [development report](docs/explainability_development.md), [model card](docs/explainability_model_card.md) and [saved reports](reports/FD001/explainability/).

## Technology Stack

### Currently Implemented

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Joblib
- Pytest
- Git and GitHub
- XGBoost
- Optuna
- PyTorch
- SHAP

### Planned Technologies
- Ollama
- LangChain
- FastAPI
- Streamlit
- Docker
- ONNX Runtime
- GitHub Actions

## Project Structure

```text
engine-health-copilot/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- notebooks/
|   |-- 01_exploratory_data_analysis.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- preprocessing/
|       |-- __init__.py
|       |-- data_loader.py
|       |-- feature_engineering.py
|       |-- data_splitter.py
|       |-- pipeline.py
|
|-- configs/
|-- docs/
|-- src/evaluation/
|-- src/models/
|-- models/
|
|-- tests/
|   |-- __init__.py
|   |-- conftest.py
|   |-- test_data_loader.py
|   |-- test_feature_engineering.py
|   |-- test_data_splitter.py
|   |-- test_pipeline.py
|
|-- reports/
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/23Khushii/Engine-Health-Copilot-Explainable-Predictive-Maintenance-for-Turbofan-Engines.git engine-health-copilot

cd engine-health-copilot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-lstm-cpu.txt
```

### 4. Download the dataset

Download the NASA C-MAPSS dataset and extract the
dataset files into:

```text
data/raw/
```

The initial pipeline requires:

```text
train_FD001.txt
test_FD001.txt
RUL_FD001.txt
```

Raw datasets and generated model artifacts are excluded
from version control.

## Running the Preprocessing Pipeline

Execute from the project root:

```bash
python -m src.preprocessing.pipeline
```

The pipeline generates:

```text
data/processed/FD001/train.csv
data/processed/FD001/validation.csv
data/processed/FD001/test.csv
data/processed/FD001/test_last_cycle.csv
```

Preprocessing artifacts are saved to:

```text
models/FD001/preprocessing/
```

## Reproducing XGBoost

From the project root, after preprocessing:

```bash
python -m src.evaluation.validation
python -m src.models.baselines
python -m src.models.linear_regression
python -m src.models.xgboost_model
python -m src.evaluation.cross_validation
python -m src.models.rul_target_experiment
python -m src.models.feature_experiment
```

The optimization and final-training workflow requires locally generated Optuna databases and fold reports. See the development methodology for details. Model binaries and databases are not distributed in this repository.

## Automated Testing

Run all tests:

```bash
python -m pytest tests/ -v
```

Generate the coverage report:

```bash
python -m pytest tests/ -q --cov=src --cov-report=term-missing
```

### Current Test Results

| Metric | Result |
|--------|--------|
| Total tests | 1088 |
| Passed | 1088 |
| Failed | 0 |
| Skipped | 0 |
| Statement coverage | 57% (earlier 1035-test run; not remeasured) |
| Warnings | 33 |

### Historical module coverage (earlier run)

| Module | Coverage |
|--------|----------|
| Data loader | 63% |
| Data splitter | 55% |
| Feature engineering | 71% |
| Preprocessing pipeline | 65% |

The tests validate data integrity, RUL calculations,
engine separation, causal feature engineering, feature
normalization, and preprocessing artifact restoration.

## Development Roadmap

### Phase 1 - Project Foundation

- [x] Repository and environment setup
- [x] Dataset acquisition
- [x] Exploratory data analysis
- [x] RUL label generation
- [x] Feature engineering
- [x] Engine-wise data splitting
- [x] Reusable preprocessing pipeline
- [x] Automated testing

### Phase 2 - RUL Prediction Models

- [x] Baseline regression models
- [x] XGBoost RUL prediction
- [x] LSTM RUL prediction
- [x] XGBoost hyperparameter optimization
- [x] LSTM architecture and configuration experiments
- [x] Model benchmarking
- [x] Hybrid fusion and CPU reproducibility

### Phase 3 - Engine Health Intelligence

- [x] Isolation Forest anomaly detection
- [x] SHAP-based explainability
- [ ] Prediction uncertainty estimation
- [ ] Engine health scoring
- [ ] Maintenance risk assessment

### Phase 4 - Generative AI Copilot

- [ ] Technical knowledge base
- [ ] Retrieval-augmented generation
- [ ] Local LLM integration
- [ ] Evidence-grounded health reports

### Phase 5 - Application Development

- [ ] FastAPI inference backend
- [ ] Streamlit fleet dashboard
- [ ] Engine-specific health visualization
- [ ] Interactive AI assistant

### Phase 6 - Deployment and Optimization

- [ ] Docker containerization
- [ ] ONNX inference optimization
- [ ] CI/CD with GitHub Actions
- [ ] Extended automated testing
- [ ] Final technical documentation

## Limitations

This project uses simulated turbofan degradation data.

It is intended for research, educational, and portfolio
purposes. It is not a certified aviation maintenance
or safety-critical decision-making system.

## Author

**Khushi Sahu**

B.Tech Electronics and Communication Engineering
(Artificial Intelligence and Machine Learning)

Interests: Applied AI, Machine Learning, Intelligent Systems,
Predictive Maintenance and Aerospace AI.

GitHub: https://github.com/23Khushii

## Acknowledgements

NASA Prognostics Center of Excellence for providing
the C-MAPSS turbofan engine degradation dataset.

## Empirical RUL uncertainty (U2)

Selected predicted-RUL-conditioned symmetric residual intervals using 400 out-of-fold observations from 80 development engines. Default target 90%; 80% and 95% supported. Margins change at 50 and 100 cycles. Lower bounds clipped at zero; upper bounds uncapped. Development 90% coverage 90%, mean width 88.33 cycles; critical coverage 94.03% (63/67), width 15.11 cycles. All-points engine coverage 68.75%. Official benchmark evaluated after selection, without tuning.

```text
 Target_Coverage  Coverage      Width    Winkler  Lower_Miss  Upper_Miss
            0.80      0.86  51.773617  60.481922        0.09        0.05
            0.90      0.92  72.295049  76.309230        0.04        0.04
            0.95      0.99 109.927298 110.407838        0.01        0.00
```

These are empirical conformal-inspired intervals, not formal split-conformal guarantees. Models were selected on development data and refitted on all training engines; repeated engine observations are dependent. The official benchmark was previously evaluated for point prediction. No independent calibration cohort exists. Lower misses mean actual RUL below the lower bound; intervals are not safety guarantees or failure probabilities.

## Engine health scoring

H6 is the selected RUL-capped composite index. Development correlation 0.890866; critical detection 67/67; no early critical alerts. Official evaluation pending. See [development](docs/health_scoring_development.md) and [model card](docs/health_scoring_model_card.md).

## Failure risk assessment (FD001)

R2 is frozen from development comparison: interval ramp with bounded anomaly boost, horizons 10/25/50 cycles, alert threshold 50. Categories use cutoffs 20/40/60/80; Moderate spans the alert threshold. Scores are heuristic urgency indices, not probabilities. Zero does not establish absence of risk. R4 remains exploratory. Development has no positive 10-cycle events. Official benchmark uses previously evaluated test engines; no tuning on these results. H6 and 90% empirical intervals are required for benchmark reproduction. Research prototype, not an aviation maintenance decision system.

Run `python -m src.failure_risk.benchmark` for the frozen official comparison.

### Fleet maintenance prioritization
Research-only fleet ranking defaults to P1 (ascending conservative RUL bound, then point RUL and engine ID). Independent urgency tiers and reason codes accompany ranking; capacity selects review candidates without changing tiers. Run `python -m src.fleet_prioritization.experiment` and `python -m src.fleet_prioritization.benchmark` to reproduce reports. See [model card](docs/fleet_prioritization_model_card.md).

### Unified intelligence

Use `src.intelligence.HealthIntelligenceEngine` for fleet and individual assessments, temporal history, on-demand SHAP and JSON reports. See [architecture](docs/unified_intelligence_architecture.md). Research-only; not certified maintenance guidance.
