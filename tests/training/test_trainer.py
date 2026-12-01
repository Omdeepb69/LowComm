import copy

import pytest
import torch
from torch import Tensor

from lowcomm.training.model import GPT, param_dict
from lowcomm.training.schedule import WarmupCosine
from lowcomm.training.trainer import InnerTrainer, TrainConfig, evaluate, lm_loss
from tests.training.conftest import TINY

CPU = torch.device("cpu")
CONFIG = TrainConfig(schedule=WarmupCosine(peak_lr=3e-3, warmup_steps=5, total_steps=50))


def random_batches(n: int, batch_size: int = 4, seed: int = 0) -> list[tuple[Tensor, Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        idx = torch.randint(0, TINY.vocab_size, (batch_size, TINY.seq_len + 1), generator=gen)
        out.append((idx[:, :-1], idx[:, 1:]))
    return out


def assert_same_params(a: GPT, b: GPT) -> None:
    pa, pb = param_dict(a), param_dict(b)
    assert pa.keys() == pb.keys()
    for name in pa:
        assert torch.equal(pa[name], pb[name]), name


def test_matches_a_hand_written_adamw_loop_exactly(tiny_model: GPT) -> None:
    reference = copy.deepcopy(tiny_model)
    batches = random_batches(10)

    InnerTrainer(tiny_model, CONFIG, CPU).train(batches, first_step=0, max_steps=10)

    matrices = [p for p in reference.parameters() if p.dim() >= 2]
    vectors = [p for p in reference.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": matrices, "weight_decay": 0.1}, {"params": vectors, "weight_decay": 0.0}],
        betas=(0.9, 0.95),
    )
    for step, (inputs, targets) in enumerate(batches):
        for group in opt.param_groups:
            group["lr"] = CONFIG.schedule(step)
        opt.zero_grad()
        lm_loss(reference(inputs), targets).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        opt.step()

    assert_same_params(tiny_model, reference)


def test_same_seed_gives_bit_identical_runs() -> None:
    models = []
    for _ in range(2):
        torch.manual_seed(0)
        model = GPT(TINY)
        InnerTrainer(model, CONFIG, CPU).train(random_batches(5), first_step=0, max_steps=5)
        models.append(model)
    assert_same_params(*models)


def test_memorizes_a_fixed_batch(tiny_model: GPT) -> None:
    batch = random_batches(1)
    trainer = InnerTrainer(tiny_model, CONFIG, CPU)
    initial = evaluate(tiny_model, batch, CPU)

    trainer.train(batch * 50, first_step=0, max_steps=50)

    assert evaluate(tiny_model, batch, CPU) < 0.5 * initial


def test_reports_steps_and_tokens_when_batches_run_out(tiny_model: GPT) -> None:
    result = InnerTrainer(tiny_model, CONFIG, CPU).train(
        random_batches(3, batch_size=4), first_step=0, max_steps=10
    )

    assert result.steps_done == 3
    assert result.tokens_done == 3 * 4 * TINY.seq_len
    assert result.skipped_steps == 0


def test_stops_at_max_steps(tiny_model: GPT) -> None:
    result = InnerTrainer(tiny_model, CONFIG, CPU).train(
        random_batches(10), first_step=0, max_steps=4
    )
    assert result.steps_done == 4


def test_lr_comes_from_global_step_not_trainer_history(tiny_model: GPT) -> None:
    trainer = InnerTrainer(tiny_model, CONFIG, CPU)

    trainer.train(random_batches(1), first_step=30, max_steps=1)

    assert trainer.optimizer.param_groups[0]["lr"] == CONFIG.schedule(30)


def test_fp16_requires_cuda(tiny_model: GPT) -> None:
    fp16 = TrainConfig(schedule=CONFIG.schedule, fp16=True)
    with pytest.raises(ValueError, match="CUDA"):
        InnerTrainer(tiny_model, fp16, CPU)


def test_evaluate_leaves_parameters_unchanged(tiny_model: GPT) -> None:
    before = copy.deepcopy(tiny_model)
    evaluate(tiny_model, random_batches(2), CPU)
    assert_same_params(tiny_model, before)


def test_evaluate_rejects_empty_input(tiny_model: GPT) -> None:
    with pytest.raises(ValueError, match="no batches"):
        evaluate(tiny_model, [], CPU)
