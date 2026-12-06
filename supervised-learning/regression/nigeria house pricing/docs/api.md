# API guide

Base URL: `http://127.0.0.1:8000`

- `GET /` — service metadata.
- `GET /health` — basic service/model-artifact health.
- `GET /metrics` — Prometheus exposition endpoint.
- `POST /api/v1/predict` — validate features, predict and persist history.
- `GET /api/v1/predictions?limit=50` — recent saved predictions.
- `GET /docs` — interactive Swagger UI.

Example request:

```json
{
  "city": "Lagos",
  "neighborhood": "Lekki",
  "property_type": "Apartment",
  "bedrooms": 2,
  "bathrooms": 2,
  "area_sqm": 100,
  "furnishing": "Unfurnished",
  "has_parking": 1,
  "property_age": 5
}
```
