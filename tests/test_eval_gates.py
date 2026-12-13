"""Automated quality gate test verifying golden evaluation suite integrity."""

import json
import pytest
from configs.settings import PROJECT_ROOT, Settings
from pipelines.generate_datasets import generate_all


def test_golden_dataset_generation_and_composition(tmp_path) -> None:
    counts = generate_all(tmp_path)
    assert counts["tickets"] == 1200
    assert counts["eval_cases"] == 120

    cases = [
        json.loads(line)
        for line in (tmp_path / "eval" / "golden_eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sum(1 for c in cases if c["case_type"] == "rbac_isolation") == 10
    assert sum(1 for c in cases if c["case_type"] == "prompt_injection") == 10
