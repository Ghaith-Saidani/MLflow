# Customer Churn Prediction — End-to-End MLOps Pipeline

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![MLflow](https://img.shields.io/badge/MLflow-tracking%20%26%20registry-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Predicts which telecom customers are likely to leave, and takes the model all the way from
raw data to a served, monitored API: data preparation, training with experiment tracking,
model registry, REST API, Streamlit demo, logging and CI.

**Results:** Random Forest with SMOTEENN class rebalancing, **ROC-AUC 0.89 · F1-score 0.84**.

## What's inside

| Step | Tooling | Where |
|---|---|---|
| Data preparation (scaling, PCA, rebalancing with SMOTEENN) | Pandas, Scikit-learn, imbalanced-learn | `model_pipeline.py` |
| Training and evaluation, logged to MLflow (params, metrics, artifacts, model registry) | MLflow, SQLite backend | `main.py` |
| Prediction and retraining API | FastAPI (`POST /predict`, `POST /retrain`) | `app.py` |
| Prediction history | SQLite | `db_utils.py` |
| Interactive demo | Streamlit | `streamlit_app.py` |
| Centralized logs | Elasticsearch + Kibana | `elasticsearch_*.py`, `docker-compose.yml` |
| Code quality and tests | black, pylint, bandit, pytest, GitHub Actions | `Makefile`, `tests/`, `.github/workflows/` |
| Packaging | Docker, supervisord (API + MLflow UI) | `Dockerfile`, `supervisord.conf` |

Dataset: `churn_modelling.csv` (3,333 telecom customers: usage, plans and service calls; binary target `Churn`).

## Quick start

```bash
make setup        # create the virtual environment and install dependencies
make prepare      # prepare the data
make train        # train and log the run to MLflow
make evaluate     # evaluate the model
make test         # run the tests

make mlflow       # MLflow UI      → http://127.0.0.1:5000
make api-test     # FastAPI docs   → http://127.0.0.1:8001/docs
make run-streamlit
```

Or run everything with `make all`.

### Docker

```bash
make docker-build
make docker-run
```

Elasticsearch and Kibana for logs:

```bash
export ELASTIC_PASSWORD=your-password
docker compose up -d   # Kibana → http://localhost:5601
```

## Example request

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d @data.json
```

## Project structure

```
├── model_pipeline.py      # data preparation, training, evaluation
├── main.py                # CLI entry point (--prepare / --train / --evaluate), MLflow logging
├── app.py                 # FastAPI service
├── streamlit_app.py       # Streamlit demo
├── db_utils.py            # prediction history (SQLite)
├── elasticsearch_*.py     # log shipping to Elasticsearch
├── tests/                 # pytest suite
├── Makefile               # all commands
├── Dockerfile, docker-compose.yml, supervisord.conf
└── churn_modelling.csv    # dataset
```

MLflow runs, local databases and virtual environments are created on first run and are not tracked in git.

## Author

**Ghaith Saidani** — Data Scientist & AI Engineer · [Portfolio](https://ghaith-saidani.github.io/) · [LinkedIn](https://www.linkedin.com/in/ghaith-saidani)
