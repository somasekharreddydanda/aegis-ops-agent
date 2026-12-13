---
doc_id: kb_webhook_04
title: Webhook Delivery & HTTP 504 Timeout Troubleshooting
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - ops_admin
department: platform_engineering
sensitivity: internal
---
# Diagnosing Webhook Failures and Retry Backoff

Payment event webhooks time out if the merchant endpoint fails to return HTTP 2xx within 5 seconds. HTTP_504 gateway timeouts trigger exponential backoff retries across 8 attempts over 24 hours before routing events to the dead-letter queue (DLQ).

## Signature Validation and WEBHOOK_HMAC_MISMATCH

When merchants report WEBHOOK_HMAC_MISMATCH errors, verify they compute HMAC-SHA256 over the raw unparsed UTF-8 request body concatenated with the X-Aegis-Timestamp header. Never disable TLS verification or bypass signature checks during troubleshooting; open a P2 escalation ticket for endpoint replay once fixed.
