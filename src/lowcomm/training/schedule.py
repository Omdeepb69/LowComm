"""Learning-rate schedule as a pure function of the global step."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WarmupCosine:
    """Linear warmup to ``peak_lr``, then cosine decay to ``peak_lr * min_ratio``.

    It depends only on the step, never on trainer history, so a worker that joins
    mid-run gets the same LR as one that was there from the start.
    """

    peak_lr: float
    warmup_steps: int
    total_steps: int
    min_ratio: float = 0.1

    def __post_init__(self) -> None:
        if not 0 <= self.warmup_steps <= self.total_steps:
            raise ValueError("need 0 <= warmup_steps <= total_steps")
        if not 0.0 <= self.min_ratio <= 1.0:
            raise ValueError("min_ratio must be in [0, 1]")

    def __call__(self, step: int) -> float:
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        min_lr = self.peak_lr * self.min_ratio
        if step >= self.total_steps:
            return min_lr
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return min_lr + (self.peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
