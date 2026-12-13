---
doc_id: kb_auth_06
title: API Authentication, JWT Expiry & mTLS Runbook
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - ops_admin
department: platform_engineering
sensitivity: internal
---
# Resolving HTTP 401 and 403 Gateway Rejections

Error JWT_EXPIRED_401 indicates the OAuth2 client-credentials access token exceeded its 900-second TTL or experienced clock skew exceeding 60 seconds. Error HTTP_403_MTLS_PIN_MISMATCH occurs when a merchant rotates leaf TLS certificates without uploading the new SHA-256 public key fingerprint in the developer portal.

## Secret Hygiene Rule

Support staff must instruct merchants to rotate compromised API keys immediately if plaintext secrets (`sk-...`) appear in ticket logs, and verify PII masking redacted any leaked credentials prior to escalation.
