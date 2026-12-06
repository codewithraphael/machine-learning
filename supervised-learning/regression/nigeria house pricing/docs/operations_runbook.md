# Operations runbook

## API reports unhealthy
1. Check container/process logs and `/health`.
2. Confirm the model artifact exists at `MODEL_PATH`.
3. Confirm database connectivity and disk capacity.
4. If a new artifact caused errors, roll back to the last approved artifact.

## Prediction latency increases
1. Inspect request latency histograms and application logs.
2. Check CPU/memory, database connection pool and Redis health.
3. Compare cold-start and warm prediction latency.
4. Do not add caching until cache keys, TTL and invalidation are understood.

## Model quality degrades
1. Verify actual outcomes are reliable and joined to predictions correctly.
2. Compare current feature distributions to training reference data.
3. Evaluate on a time-based holdout and important geography/property slices.
4. Retrain only with validated data and compare against the currently approved model.
5. Require review and rollback capability before promotion.

## Incident principles
Preserve logs, avoid exposing personal data, communicate impact, record decisions,
and conduct a post-incident review. Define real on-call contacts and SLAs before launch.
