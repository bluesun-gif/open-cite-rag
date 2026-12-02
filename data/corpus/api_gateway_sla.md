# API Gateway & Rate-Limit SLA Runbook

## Throughput & Latency Targets
The production API gateway enforces a p95 response latency target of 180 ms for cached read routes and 650 ms for uncached search queries. Availability is measured monthly with an SLO of 99.95%, which allows 21.6 minutes of unscheduled downtime per 30-day window.

## Rate Limiting & Backoff Policy
Authenticated API clients are limited to 120 requests per minute per API key with a burst allowance of 25 requests. When a client exceeds its quota, the gateway returns HTTP 429 Too Many Requests with a `Retry-After` header in integer seconds. Callers must use exponential backoff starting at 0.5 seconds with full jitter and cap retries at 4 attempts.

## Health & Readiness Probes
The `/healthz` endpoint checks PostgreSQL connectivity with a 2-second timeout and Redis ping with a 1-second timeout. Load balancers mark an instance unhealthy after 3 consecutive probe failures spaced 10 seconds apart.
