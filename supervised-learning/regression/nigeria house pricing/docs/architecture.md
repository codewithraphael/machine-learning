# Architecture and component responsibilities

## Online inference
1. The browser collects property attributes and sends JSON to FastAPI.
2. Pydantic validates types and bounds before business logic runs.
3. The inference service loads one serialized sklearn Pipeline at process start.
4. The Pipeline applies the exact training-time imputers, scaling and one-hot encoding.
5. The model returns a monthly rent estimate.
6. SQLAlchemy writes a prediction history record; Redis can cache repeated inputs.
7. FastAPI returns JSON and emits request logs. `/metrics` exposes Prometheus metrics.

## Offline training
1. Ingestion reads raw data and checks schema.
2. Validation checks basic domain constraints.
3. Cleaning removes duplicate/invalid rows.
4. Feature engineering selects the canonical model columns.
5. A fixed random split is used for this demo; production should use time/geography-aware splits.
6. A single sklearn Pipeline is trained and evaluated.
7. Joblib saves the complete preprocessing + model bundle; MLflow logs params, metrics and model.
8. A human-reviewed registry/promotion process should select deployable artifacts.

## Reliability boundaries
The API should not train models in a request. Keep training and serving as separate workloads.
Use immutable artifacts, health/readiness probes, timeouts, resource limits and rollback procedures.
