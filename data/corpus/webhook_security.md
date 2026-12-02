# Outgoing Webhook Security Specification

## Signature Header Format
Every outgoing webhook POST request carries four headers: `X-Event-Type`, `X-Delivery-Id`, `X-Timestamp`, and `X-Signature`. The signature header uses the format `t=<unix_seconds>,v1=<hex_digest>`, where `<hex_digest>` is computed as `HMAC-SHA256(secret, "{timestamp}.{raw_utf8_body}")`.

## Replay Protection & Verification
Receivers must verify the signature using constant-time comparison (`hmac.compare_digest` in Python or `crypto.timingSafeEqual` in Node.js) against the exact raw request bytes prior to JSON parsing. Requests whose timestamp differs from current UTC epoch time by more than 300 seconds must be rejected with HTTP 401 Unauthorized to block replay attacks.

## SSRF Controls & Retry Schedule
Webhook target URLs must use `http://` or `https://` and must block cloud instance metadata addresses (`169.254.169.254`, `169.254.170.2`, `metadata.google.internal`). Delivery workers retry only transient HTTP 429 and 5xx failures up to 3 attempts using linear backoff, while 4xx client errors stop immediately.
