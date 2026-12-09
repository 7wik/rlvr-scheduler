"""Name -> class for every component, so the YAML can pick components by name."""
from __future__ import annotations

import inspect
from typing import Any

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.evaluators.basic import BasicEvaluator
from rlvr_scheduler.policies.mock import NoopPolicy, RandomPolicy, SolverPolicy
from rlvr_scheduler.rewards.tiered import TieredReward
from rlvr_scheduler.sources.intraday import IntradaySource
from rlvr_scheduler.trainers.none import NoTrainer

REGISTRY: dict[str, dict[str, type]] = {
    "source":    {"intraday": IntradaySource},
    "codec":     {"edit": EditCodec},
    "reward":    {"tiered": TieredReward},
    "trainer":   {"none": NoTrainer},
    "policy":    {"noop": NoopPolicy, "random": RandomPolicy, "solver": SolverPolicy},
    "evaluator": {"basic": BasicEvaluator},
}


def build(kind: str, spec: dict[str, Any] | str, **deps: Any) -> Any:
    """Build one component from its YAML spec.

    `spec` is either a bare name ("noop") or a dict with "name" plus settings ({"name": "random", "seed": 0}).
    The settings become constructor keyword arguments; a typo reaches the constructor and fails there
    with TypeError. `deps` are shared objects (codec, reward) that run.py offers; each class gets only
    the ones its constructor names, so NoopPolicy() gets nothing and BasicEvaluator gets codec and reward.
    """
    if isinstance(spec, str):
        spec = {"name": spec}
    settings = {k: v for k, v in spec.items() if k != "name"}
    name = spec["name"]
    choices = REGISTRY[kind]
    if name not in choices:
        raise ValueError(f"unknown {kind} {name!r}; choices: {sorted(choices)}")
    cls = choices[name]
    wanted = inspect.signature(cls).parameters
    given = {k: v for k, v in deps.items() if k in wanted}
    return cls(**given, **settings)
