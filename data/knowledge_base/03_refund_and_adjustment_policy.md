---
doc_id: kb_refund_03
title: Refund Reversal & Fee Adjustment Policy
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - finance_approver
  - ops_admin
department: payments_ops
sensitivity: internal
---
# Partial Credit and Fee Reversal Rules

Merchant fee reversals and customer refund adjustments are processed through the settlement adjustment ledger. Adjustments up to $500.00 require verified transaction reference and idempotency key to prevent double-crediting on network retries.

## High-Value Financial Adjustment Controls

Any refund adjustment or fee reversal exceeding $500.00—and all direct execute_settlement_adjustment mutations—must pass a Human-in-the-Loop (HITL) approval gate by a finance_approver, tier2_specialist, or ops_admin. Maximum single adjustment cap is $25,000.00 per ledger posting.
