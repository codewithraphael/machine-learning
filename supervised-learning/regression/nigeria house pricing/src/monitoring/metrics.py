from prometheus_client import Counter, Histogram

PREDICTION_COUNT = Counter("rent_prediction_requests_total", "Total prediction requests")
PREDICTION_LATENCY = Histogram("rent_prediction_latency_seconds", "Prediction request latency")
