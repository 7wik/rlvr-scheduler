"""The "no training" trainer: used by rows that evaluate a policy as it is (smoke, baselines)."""
from __future__ import annotations

from typing import Any

from rlvr_scheduler.interfaces import InstanceSource, Policy, Reward, Trainer


class NoTrainer(Trainer):
    """Does nothing: `train` hands back the very policy it was given."""

    def train(self, policy: Policy, source: InstanceSource, reward: Reward,
              cfg: dict[str, Any]) -> Policy:
        return policy
