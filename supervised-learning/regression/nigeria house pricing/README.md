# House Rent Prediction — Production-Oriented ML Reference Project

An end-to-end reference implementation for predicting monthly house rent in Nigeria.
It demonstrates data ingestion and validation, feature engineering, reproducible training,
experiment tracking, model packaging, FastAPI serving, PostgreSQL persistence, Redis caching,
monitoring hooks, scheduled retraining, tests, CI, Docker, Kubernetes and Terraform scaffolding.

> **Important:** The included CSV is synthetic learning data. The project is an educational
> production-oriented reference, not a validated rent valuation service. Do not use its
> predictions for financial, tenancy, lending or legal decisions. Replace the data, validate
> the model with domain experts, conduct security review and complete deployment hardening
> before real-world use.

## Architecture (request path)

```text
Browser
  │ HTTPS (TLS terminated at ingress/load balancer)
  ▼
Frontend (HTML/CSS/JS)
  │ JSON over REST
  ▼
FastAPI ── Pydantic validation ── request ID / structured logs
  │
  ├── Redis cache (optional; prediction response cache)
  │
  ├── Model service
  │     └── versioned sklearn Pipeline artifact (preprocessor + estimator)
  │
  └── PostgreSQL
        └── prediction audit/history records

Offline ML lifecycle

Raw data → ingestion → validation → cleaning → feature engineering
         → train/validation/test → experiment tracking (MLflow)
         → evaluation gates → model artifact/registry → deployment
         → prediction monitoring → drift report → scheduled retraining
```

## Repository map

- `src/data`: ingestion, validation, cleaning and splitting.
- `src/features`: feature creation and reusable sklearn preprocessing.
- `src/models`: training, evaluation, prediction and model registry helpers.
- `src/api`: FastAPI application, routes, schemas, middleware and dependencies.
- `src/database`: SQLAlchemy engine, tables and repository functions.
- `src/services`: inference orchestration, cache and health checks.
- `src/monitoring`: metrics, drift reports and monitoring hooks.
- `src/utils`: configuration, logging and shared helpers.
- `configs`: environment-specific settings.
- `data`: raw/interim/processed sample data.
- `artifacts`: local model outputs and evaluation reports (generated).
- `mlruns`: local MLflow tracking store (generated).
- `airflow`: scheduled retraining DAG and Airflow configuration.
- `scripts`: repeatable operational commands.
- `tests`: unit, integration and API tests.
- `frontend`: browser client.
- `infra`: Docker, Kubernetes and Terraform deployment scaffolding.
- `.github/workflows`: CI and image-build workflows.
- `docs`: architecture, API, operations, model card and runbooks.

## Quick start (local development)

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m scripts.generate_sample_data
python -m src.models.train
python -m src.models.evaluate
uvicorn src.api.main:app --reload
```

Open:
- API docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Frontend: open `frontend/index.html` in a browser (or serve it with `python -m http.server 5500 --directory frontend`).

The API uses SQLite by default for a zero-setup local run. Set `DATABASE_URL` to PostgreSQL for a shared environment.

## Run tests

```bash
pytest -q
```

## Run MLflow locally

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Training logs parameters, metrics and the model when MLflow is reachable. If MLflow is not running,
training still saves a local Joblib artifact.

## Run the container stack

```bash
docker compose up --build
```

The Compose stack includes the API, PostgreSQL, Redis and MLflow. The API container trains a
demo model only when no artifact exists. For a production release, train in a separate pipeline
and promote an immutable, reviewed model artifact instead of training during application startup.

## Scheduled retraining

The Airflow DAG in `airflow/dags/retrain_model.py` is a starter orchestration example.
It runs sample-data generation, training and evaluation. Configure Airflow connections,
secrets, schedules, data access and promotion gates before enabling it in a real environment.

## Production-readiness work still required

1. Replace synthetic data with licensed, representative, regularly refreshed rental data.
2. Define geography/time-based splits and prevent leakage; validate on future periods and unseen areas.
3. Add domain review, fairness analysis, uncertainty intervals and a documented model approval policy.
4. Use managed secrets, TLS, authentication/authorization, rate limits, restrictive CORS and network policies.
5. Use a managed database, object storage and a remote MLflow backend with access controls.
6. Add database migrations, backup/restore tests, retention policies and privacy review.
7. Add deployment approvals, signed images, dependency scanning, SBOMs and rollback automation.
8. Configure alert thresholds, dashboards, on-call ownership and a tested retraining/promotion workflow.
9. Load-test the service and set resource requests/limits, autoscaling and disaster-recovery objectives.

See `docs/` for detailed walkthroughs. `infra/kubernetes/` and `infra/terraform/` are templates,
not turnkey cloud infrastructure.
