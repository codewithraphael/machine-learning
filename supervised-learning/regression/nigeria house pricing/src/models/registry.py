"""Small local registry helper. Use a governed remote registry for real deployments."""
import json
from pathlib import Path

REGISTRY_PATH = Path("artifacts/model_registry.json")

def register_model(version: str, artifact_path: str, metrics: dict, stage: str = "candidate") -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(REGISTRY_PATH.read_text()) if REGISTRY_PATH.exists() else []
    records.append({"version": version, "artifact_path": artifact_path, "metrics": metrics, "stage": stage})
    REGISTRY_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")

def promote_model(version: str, stage: str = "production") -> None:
    if not REGISTRY_PATH.exists():
        raise FileNotFoundError("No model registry exists")
    records = json.loads(REGISTRY_PATH.read_text())
    matches = [record for record in records if record["version"] == version]
    if not matches:
        raise ValueError(f"Unknown model version: {version}")
    for record in records:
        if record["stage"] == stage:
            record["stage"] = "archived"
    matches[-1]["stage"] = stage
    REGISTRY_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")
