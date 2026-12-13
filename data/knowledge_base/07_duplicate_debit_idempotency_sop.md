---
doc_id: kb_duplicate_07
title: Duplicate Debit & Idempotency Replay SOP
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - finance_approver
  - ops_admin
department: payments_ops
sensitivity: internal
---
# Investigating Double Charges and IDEMPOTENCY_REPLAY

Duplicate debit reports happen when client checkout code retries a timed-out POST /charges call without reusing the same Idempotency-Key header. Confirm whether two distinct authorization codes exist or only a single settled capture plus a dropped pending auth hold (which auto-expires in 72 hours).

## Automated Reversal vs. HITL Settlement Credit

If two settled captures exist on the ledger for identical order reference, invoke execute_settlement_adjustment with adjustment_type=duplicate_refund and a deterministic idempotency_key derived from the ticket ID. Human approval is required prior to posting the credit.
