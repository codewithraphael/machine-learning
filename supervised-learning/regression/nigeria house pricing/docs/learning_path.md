# Suggested learning order

1. Run `scripts/generate_sample_data.py`; inspect the CSV with pandas.
2. Trace ingestion → validation → cleaning → feature engineering.
3. Study `ColumnTransformer`, `Pipeline`, train/test split and regression metrics.
4. Run training and inspect the saved Joblib bundle and MLflow run.
5. Read the FastAPI schemas, dependency injection, routes and inference service.
6. Trace one request from frontend JavaScript to database persistence.
7. Run pytest and intentionally break a schema to see tests fail.
8. Run Docker Compose and inspect API/PostgreSQL/Redis/MLflow services.
9. Study the Airflow DAG, monitoring hooks, CI workflow and Kubernetes templates.
10. Replace synthetic data and build a genuine evaluation and approval process before deployment.
