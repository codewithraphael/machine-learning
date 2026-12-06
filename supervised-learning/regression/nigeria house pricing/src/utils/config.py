from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    app_name: str = "House Rent Prediction API"
    app_env: str = "development"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    database_url: str = f"sqlite:///{ROOT_DIR / 'house_rent.db'}"
    redis_url: str = "redis://localhost:6379/0"
    redis_enabled: bool = False
    model_path: str = str(ROOT_DIR / "artifacts/models/house_rent_pipeline.joblib")
    model_version: str = "local-dev"
    mlflow_tracking_uri: str = f"file:{ROOT_DIR / 'mlruns'}"
    mlflow_experiment_name: str = "house-rent-regression"
    cors_origins: str = "http://localhost:5500,http://127.0.0.1:5500"
    rate_limit_per_minute: int = 60

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

@lru_cache
def get_settings() -> Settings:
    return Settings()
