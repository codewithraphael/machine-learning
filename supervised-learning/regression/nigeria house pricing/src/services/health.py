from pathlib import Path
from src.utils.config import get_settings

def service_health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "model_artifact_exists": Path(settings.model_path).exists(),
        "environment": settings.app_env,
    }
