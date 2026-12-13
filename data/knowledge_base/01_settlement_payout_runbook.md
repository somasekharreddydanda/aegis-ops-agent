---
doc_id: kb_settlement_01
title: Merchant Settlement & Payout Delay Runbook
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - finance_approver
  - ops_admin
department: payments_ops
sensitivity: internal
---
# Settlement Cycles and Delay Diagnosis

Standard merchant settlements follow either T+1 or T+2 banking cycles based on merchant risk tier. When payout status shows SETTLED_PENDING_BANK_ACK beyond 18:00 UTC on settlement day, verify clearing batch ID and UTR reference in the settlement ledger.

## Automated Hold Codes and Error ERR-SETTLE-409

Error ERR-SETTLE-409 occurs when a payout batch encounters a bank holiday cutoff or beneficiary IBAN mismatch. For ACH_RETURN_R01 or R03 returns, pause automatic retry and verify updated bank account documentation before re-queuing disbursement.

## Release Eligibility and Human Approval Gates

For payouts flagged HELD_COMPLIANCE_CHECK, Tier 1 agents must not release funds directly. If the merchant hold has cleared and adjustment amount is up to $500.00, create an escalation ticket; settlement adjustments above $500.00 or manual payout_release executions require explicit finance_approver or ops_admin HITL sign-off via execute_settlement_adjustment.
