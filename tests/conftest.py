"""Shared pytest fixtures. `tiny_tasks` gives every component's tests the 10 cached tasks
from tests/fixtures/tiny_tasks.jsonl (see tests/fixtures/README.md), without needing `sources`."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from intraday_activity_reoptimizer.core.model import load_instance

from rlvr_scheduler.interfaces import AnswerKey, Task

FIXTURES = Path(__file__).parent / "fixtures"


def load_tiny_records() -> list[dict]:
    """The raw jsonl records (instance dict, answer, cpsat_status, hillclimb_score)."""
    with open(FIXTURES / "tiny_tasks.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def record_to_task(rec: dict) -> Task:
    a = rec["answer"]
    answer = AnswerKey(
        score_before=a["score_before"],
        score_opt=a["score_opt"],
        solution={aid: datetime.fromisoformat(ts) for aid, ts in a["solution"].items()},
    )
    return Task(id=rec["id"], question=load_instance(rec["instance"]), answer=answer)


@pytest.fixture
def tiny_records() -> list[dict]:
    return load_tiny_records()


@pytest.fixture
def tiny_tasks() -> list[Task]:
    """Fresh Task objects for each test, so one test can never leak a mutation into another."""
    return [record_to_task(r) for r in load_tiny_records()]
