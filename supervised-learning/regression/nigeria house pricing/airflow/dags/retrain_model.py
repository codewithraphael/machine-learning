from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="house_rent_retraining",
    start_date=datetime(2025, 1, 1),
    schedule="@monthly",
    catchup=False,
    tags=["ml", "house-rent"],
) as dag:
    validate = BashOperator(
        task_id="validate_data",
        bash_command="cd /opt/house-rent && python -m scripts.validate_data",
    )
    train = BashOperator(
        task_id="train_model",
        bash_command="cd /opt/house-rent && python -m src.models.train",
    )
    evaluate = BashOperator(
        task_id="evaluate_model",
        bash_command="cd /opt/house-rent && python -m src.models.evaluate",
    )
    validate >> train >> evaluate
