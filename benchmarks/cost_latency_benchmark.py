"""Cost and latency benchmark: Unrouted Full-LLM Baseline vs. Cached + Tiered AegisOps Pipeline."""

import asyncio
import json
import numpy as np
from configs.settings import PROJECT_ROOT, get_settings
from aegis_ops.agents.workflow import AegisOpsOrchestrator
from aegis_ops.domain.models import TriageRequest


async def run_benchmark(baseline_unit_cost: float = 0.420, repeat_prefix_count: int = 40) -> dict:
    settings = get_settings()
    eval_path = settings.data_dir / "eval" / "golden_eval.jsonl"
    if not eval_path.exists():
        from pipelines.generate_datasets import generate_all

        generate_all(settings.data_dir)

    raw_cases = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Build queue with explicit repeated inquiries (documented modeled cache workload)
    stream = list(raw_cases) + list(raw_cases[:repeat_prefix_count])

    orch = AegisOpsOrchestrator(settings=settings)
    orch.semantic_cache.clear()

    routed_costs: list[float] = []
    routed_latencies: list[float] = []
    cache_hits = 0
    tier_counts: dict[str, int] = {}

    for idx, case in enumerate(stream, start=1):
        req = TriageRequest(
            ticket_id=f"BMK-{idx:04d}",
            subject=case["subject"],
            body=case["body"],
            merchant_id=case["merchant_id"],
            user_role=case["user_role"],
            requested_amount_usd=case.get("requested_amount_usd"),
            bypass_cache=False,
        )
        resp = await orch.run_triage(req)
        routed_costs.append(resp.estimated_cost_usd)
        routed_latencies.append(resp.latency_ms)
        if resp.cache_hit:
            cache_hits += 1
        tier_counts[resp.route_tier] = tier_counts.get(resp.route_tier, 0) + 1

    avg_routed_cost = float(np.mean(routed_costs))
    cost_reduction_pct = (1.0 - (avg_routed_cost / baseline_unit_cost)) * 100.0

    report = {
        "total_tickets": len(stream),
        "exact_duplicate_tickets_appended": repeat_prefix_count,
        "measurement_type": "modeled_tier_unit_cost_not_live_cloud_billing",
        "baseline_unrouted_cost_per_ticket_usd": baseline_unit_cost,
        "aegis_avg_cost_per_ticket_usd": round(avg_routed_cost, 4),
        "cost_reduction_pct": round(cost_reduction_pct, 2),
        "semantic_cache_hits": cache_hits,
        "semantic_cache_hit_rate": round(cache_hits / len(stream), 4),
        "p50_latency_ms": round(float(np.percentile(routed_latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(routed_latencies, 95)), 2),
        "tier_distribution": tier_counts,
    }

    results_dir = PROJECT_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "cost_latency_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = asyncio.run(run_benchmark())
    print(json.dumps(res, indent=2))
