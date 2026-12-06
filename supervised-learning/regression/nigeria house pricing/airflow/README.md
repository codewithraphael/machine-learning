# Airflow orchestration

The DAG is a starter scheduled retraining workflow. Mount the repository at `/opt/house-rent`
in your Airflow worker and install the project's dependencies in the worker image. Configure
the scheduler timezone, data credentials, secrets backend, alerting and a model-quality
promotion gate before enabling this DAG in a production environment.
