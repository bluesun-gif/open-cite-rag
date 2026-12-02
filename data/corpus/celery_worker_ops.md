# Celery Async Worker & Dead-Letter Operations

## Queue Separation & Concurrency
Background tasks are routed across dedicated Redis-backed queues (`ingest`, `ocr`, `extract`, `embed`, `reconcile`) so slow 300-DPI OCR jobs never starve fast webhook deliveries or search indexing. On 16 GB hosts, configure `--concurrency=2` and `--max-tasks-per-child=50` so OCR and PDF rendering memory returns to the operating system cleanly between batches.

## Delivery Reliability & Idempotency
Enable `task_acks_late=True`, `worker_prefetch_multiplier=1`, and `task_reject_on_worker_lost=True` so a crashed worker never silently drops an in-flight job. Every file ingestion task computes a SHA-256 content hash first to guarantee idempotent retries without duplicating database records.

## Monitoring & Backpressure
Trigger an alert when queue depth stays above 250 pending jobs for 5 consecutive minutes or when worker RSS exceeds 80% of its container memory limit.
