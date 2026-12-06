import hashlib
import json
import logging
from src.utils.config import get_settings

logger = logging.getLogger(__name__)

class PredictionCache:
    def __init__(self):
        self.client = None
        settings = get_settings()
        if settings.redis_enabled:
            try:
                import redis
                self.client = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=1)
                self.client.ping()
            except Exception:
                logger.exception("Redis unavailable; continuing without cache")
                self.client = None

    @staticmethod
    def key(payload: dict) -> str:
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return f"rent-prediction:{digest}"

    def get(self, payload: dict):
        if not self.client:
            return None
        value = self.client.get(self.key(payload))
        return json.loads(value) if value else None

    def set(self, payload: dict, result: dict, ttl: int = 300):
        if self.client:
            self.client.setex(self.key(payload), ttl, json.dumps(result))
