# Bank Marketing ML Analytics (`v1.0.0`)

![Version](https://img.shields.io/badge/version-v1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![SQLite WAL](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![Docker Hardened](https://img.shields.io/badge/Docker-NonRoot%20ReadOnly-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Production customer term-deposit propensity analytics platform and REST inference service trained directly on the 11,162-row [Bank Marketing dataset](bank.csv) with real stratified holdout ROC-AUC evaluation, explainable top-driver attribution, SQLite WAL lead scoring CRM persistence, offline scikit-learn benchmark charts, and CSP-hardened UI.

## Live Demo & Screenshot

![Bank Marketing ML Analytics Workbench](docs/screenshot.png)

![Bank Marketing ML Analytics Demo](docs/demo.gif)

## Architecture Flow

```mermaid
flowchart LR
    A[(bank.csv 11,162 Customer Rows)] --> B[80/20 Stratified Standardizer & L2 Logistic Regression]
    B --> C[Holdout ROC-AUC & Job Cohort Evaluator]
    B --> D[POST /api/predict Propensity Engine]
    D --> E[(SQLite WAL Lead Scoring Ledger)]
    C --> F[Canvas ROC & Cohort Bar Plotter UI]
    G[scripts/analysis.py & scripts/visualize.py] --> H[model_dashboard.png & dashboard.png]
```

## Quick Start

### 1. Local Python CLI & Live Server

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Populate BANK_API_KEY and SESSION_SECRET in .env
set -a && source .env && set +a

# CLI holdout evaluation on bank.csv
python main.py evaluate --csv ./bank.csv

# Start live FastAPI Propensity Workbench
python main.py serve
```

Static exploratory charts (`dashboard.png`, `model_dashboard.png`) can be regenerated offline with:

```bash
pip install -r requirements-train.txt
python scripts/visualize.py && python scripts/analysis.py
```

### 2. Hardened Docker & Compose

```bash
cp .env.example .env
docker compose up --build -d
```

Or standalone `docker run`:

```bash
docker build -t bank-marketing-ml-analytics:v1.0.0 .
docker run -d \
  --read-only \
  --user 1000:1000 \
  --cap-drop=ALL \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -v bank_data:/app/data \
  --env-file .env \
  -p 8080:8080 \
  bank-marketing-ml-analytics:v1.0.0
```

### 3. Kubernetes, Render & VM

- Kubernetes manifests with non-root read-only securityContext: `kubectl apply -f k8s/deployment.yaml`
- Render Blueprint: `render.yaml`
- Ubuntu systemd bootstrap: `deploy/vm/bootstrap.sh`

## Testing

```bash
pytest -v
```
