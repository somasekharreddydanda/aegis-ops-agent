---
doc_id: kb_chargeback_02
title: Chargeback & Representment Dispute Playbook
allowed_roles:
  - tier1_agent
  - tier2_specialist
  - finance_approver
  - ops_admin
department: payments_ops
sensitivity: internal
---
# Chargeback Reason Codes and Evidence Deadlines

Card network disputes under Visa Reason Code 10.4 (Other Fraud - Card-Absent Environment) and Mastercard 4853 (Cardholder Dispute) carry strict 10-calendar-day representment SLA windows. Merchants with DISPUTE_RESERVE_ACTIVE require rolling 10% reserve retention until dispute ratio drops below 0.75%.

## Representment Evidence Requirements

Valid representment packages must include AVS/CVV match logs, 3DS2 authentication cryptogram (ECI 05/06), delivery tracking confirmation, and IP/device fingerprint correlation. Always open a P2 escalation ticket tagged chargeback_dispute when representment deadline is within 72 hours.
