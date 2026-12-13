# AegisOps Security & Threat Model

| Threat Vector | Control Implemented | Verification Evidence |
| :--- | :--- | :--- |
| **PII Exposure in Prompts / Logs** | `PIIMasker` with Luhn-checked PAN detection, email, phone, SSN, IBAN, and API key regexes masks inputs prior to classification, retrieval, caching, and logging. | `tests/test_security_guardrails.py` |
| **Prompt Injection & Approval Bypass** | `PromptInjectionGuard` scores instruction-override, system prompt exfiltration, HITL bypass, and delimiter spoofing signals; blocks requests prior to retrieval or tool calls (`$0` LLM spend). | `tests/test_security_guardrails.py`, `eval/run_eval.py` |
| **Cross-Role Knowledge Leakage (RBAC)** | Document chunks carry `allowed_roles`; both dense vector search (`SQLiteVectorStore` / `pgvector`) and BM25 lexical search enforce role filtering before RRF. `RBACSemanticCache` keys entries by `(user_role, department)`. | `tests/test_hybrid_retrieval.py`, `tests/test_langgraph_hitl.py` |
| **Duplicate Financial Mutations on Retries** | `IdempotencyStore` hashes `(tool_name, canonical_args)` per `idempotency_key`. Replays return stored results without re-posting; conflicting payload changes raise `IdempotencyConflictError`. | `tests/test_mcp_idempotency.py` |
| **Unauthorized Autonomous Payouts** | Financial mutations (`execute_settlement_adjustment`) trigger a LangGraph `interrupt()` checkpoint and fail closed unless resumed by an authorized `finance_approver`, `tier2_specialist`, or `ops_admin` within `$25,000` cap. | `tests/test_langgraph_hitl.py`, `tests/test_api_e2e.py` |
| **Ungrounded / Hallucinated Advice** | `CitationVerifier` audits sentence-level `[chunk_id]` tags and lexical overlap against retrieved evidence chunks. | `tests/test_security_guardrails.py`, `eval/run_eval.py` |
