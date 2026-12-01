"""The inner trainer: plain local training steps with AdamW.

In DiLoCo each worker owns one InnerTrainer for its whole life, so the AdamW
state carries over between rounds. The trainer knows nothing about rounds,
workers, or the network.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lowcomm.training.schedule import WarmupCosine


@dataclass(frozen=True)
class TrainConfig:
    schedule: WarmupCosine
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    # fp16 autocast + GradScaler, CUDA only. T4s have no bf16, and fp16 needs loss
    # scaling so small gradients don't underflow to zero.
    fp16: bool = False


@dataclass(frozen=True)
class TrainResult:
    steps_done: int
    tokens_done: int
    # Steps where fp16 overflowed and the update was skipped. Their tokens were
    # still consumed and are counted in tokens_done.
    skipped_steps: int
    mean_loss: float


def lm_loss(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())


def make_adamw(model: nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    # Weight decay only on matrices; decaying norm gains would fight normalization.
    params = list(model.parameters())
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": config.weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.schedule(0), betas=config.betas)


class InnerTrainer:
    def __init__(self, model: nn.Module, config: TrainConfig, device: torch.device) -> None:
        if config.fp16 and device.type != "cuda":
            raise ValueError("fp16 training requires a CUDA device")
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.optimizer = make_adamw(self.model, config)
        self.scaler = torch.amp.GradScaler(device.type, enabled=config.fp16)

    def train(
        self, batches: Iterable[tuple[Tensor, Tensor]], first_step: int, max_steps: int
    ) -> TrainResult:
        """Run up to ``max_steps`` steps; fewer if ``batches`` runs out first.

        ``first_step`` is the global inner-step index of the first step here. The
        LR comes from it, not from how many steps this trainer has taken.
        """
        self.model.train()
        loss_sum = torch.zeros((), device=self.device)
        steps = tokens = skipped = 0
        for inputs, targets in islice(batches, max_steps):
            for group in self.optimizer.param_groups:
                group["lr"] = self.config.schedule(first_step + steps)
            loss = self._step(inputs.to(self.device), targets.to(self.device))
            skipped += self._apply_update()
            loss_sum += loss.detach()
            steps += 1
            tokens += targets.numel()
        mean_loss = (loss_sum / steps).item() if steps else float("nan")
        return TrainResult(steps, tokens, skipped, mean_loss)

    def _step(self, inputs: Tensor, targets: Tensor) -> Tensor:
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.config.fp16):
            loss = lm_loss(self.model(inputs), targets)
        self.scaler.scale(loss).backward()
        return loss

    def _apply_update(self) -> int:
        """Clip and apply gradients. Returns 1 if fp16 overflow skipped the update."""
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # GradScaler shrinks its scale exactly when it found inf/nan and skipped.
        return int(self.scaler.get_scale() < scale_before)


@torch.no_grad()
def evaluate(
    model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]], device: torch.device
) -> float:
    """Mean loss over all batches, with the model in eval mode."""
    model.eval()
    total = torch.zeros((), device=device)
    count = 0
    for inputs, targets in batches:
        total += lm_loss(model(inputs.to(device)), targets.to(device))
        count += 1
    if count == 0:
        raise ValueError("evaluate() got no batches")
    return (total / count).item()
