import logging
import logging.config
from pathlib import Path
import yaml

def configure_logging() -> None:
    config_path = Path("configs/logging.yaml")
    if config_path.exists():
        with config_path.open(encoding="utf-8") as file:
            logging.config.dictConfig(yaml.safe_load(file))
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
