def test_database_table_is_defined():
    from src.database.models import PredictionRecord
    assert PredictionRecord.__tablename__ == "prediction_records"
