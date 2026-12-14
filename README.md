
# Engine Health Copilot

### Explainable AI-Driven Predictive Maintenance for Turbofan Engines

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Tests](https://img.shields.io/badge/tests-29%20passed-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-64%25-yellow)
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
Currently, the data preprocessing foundation is implemented.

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

The RUL cap and rolling window are experimental modeling
parameters and will be evaluated during model development.

### Data Leakage Prevention

- Training and validation engines are mutually exclusive.
- Rolling features use only current and historical observations.
- Sensor selection is fitted on training engines only.
- Normalization parameters are fitted on training data only.
- Engine identifiers and RUL labels are excluded from model inputs.
- The official test set is reserved for final benchmarking.

## Machine Learning Approach

The following models and methods are planned.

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

Planned evaluation metrics include:

- Root Mean Squared Error (RMSE).
- Mean Absolute Error (MAE).
- NASA asymmetric scoring function.
- Prediction error distribution.
- Uncertainty interval coverage.
- Inference latency.

The NASA scoring function penalizes late failure predictions
more heavily than early predictions.

Model performance results will be added after Phase 2.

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

### Planned Technologies

- XGBoost
- PyTorch
- Optuna
- SHAP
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

## Automated Testing

Run all tests:

```bash
python -m pytest tests/ -v
```

Generate the coverage report:

```bash
python -m pytest tests/ --cov=src.preprocessing --cov-report=term-missing
```

### Current Test Results

| Metric | Result |
|--------|--------|
| Total tests | 29 |
| Passed | 29 |
| Failed | 0 |
| Skipped | 0 |
| Statement coverage | 64% |

### Module Coverage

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

- [ ] Baseline regression models
- [ ] XGBoost RUL prediction
- [ ] LSTM RUL prediction
- [ ] Hyperparameter optimization
- [ ] Model benchmarking

### Phase 3 - Engine Health Intelligence

- [ ] Isolation Forest anomaly detection
- [ ] SHAP-based explainability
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
