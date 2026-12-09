"""Name -> class for every component, so the YAML can pick components by name."""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.evaluators.basic import BasicEvaluator
from rlvr_scheduler.policies.hf import QWEN_05B, QWEN_15B, HFPolicy
from rlvr_scheduler.policies.mock import NoopPolicy, RandomPolicy, SolverPolicy
from rlvr_scheduler.rewards.tiered import TieredReward
from rlvr_scheduler.sources.intraday import IntradaySource
from rlvr_scheduler.trainers.grpo import TRLGRPO
from rlvr_scheduler.trainers.none import NoTrainer
from rlvr_scheduler.trainers.sft import TRLSFT

# An entry is a class, or a class with some keyword settings filled in (functools.partial), like the
# Qwen presets. YAML settings still override a preset's values, e.g. {name: qwen-0.5b, model: <other id>}.
REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {
    "source":    {"intraday": IntradaySource},
    "codec":     {"edit": EditCodec},
    "reward":    {"tiered": TieredReward},
    "trainer":   {"none": NoTrainer, "sft": TRLSFT, "grpo": TRLGRPO},
    "policy":    {
        "noop": NoopPolicy, "random": RandomPolicy, "solver": SolverPolicy,
        "qwen-0.5b": functools.partial(HFPolicy, model=QWEN_05B[0], revision=QWEN_05B[1], name="qwen-0.5b"),
        "qwen-1.5b": functools.partial(HFPolicy, model=QWEN_15B[0], revision=QWEN_15B[1], name="qwen-1.5b"),
    },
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
