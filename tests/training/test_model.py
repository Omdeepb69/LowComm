import math

import pytest
import torch

from lowcomm.training.model import GPT, GPTConfig, param_dict
from lowcomm.training.trainer import lm_loss
from tests.training.conftest import TINY


@torch.no_grad()
def test_future_tokens_do_not_affect_past_logits(tiny_model: GPT) -> None:
    idx = torch.randint(0, TINY.vocab_size, (2, TINY.seq_len))
    changed = idx.clone()
    cut = TINY.seq_len // 2
    changed[:, cut:] = (changed[:, cut:] + 1) % TINY.vocab_size

    before, after = tiny_model(idx), tiny_model(changed)

    assert torch.equal(before[:, :cut], after[:, :cut])
    assert not torch.equal(before[:, cut:], after[:, cut:])


@torch.no_grad()
def test_initial_loss_is_close_to_uniform_guess(tiny_model: GPT) -> None:
    idx = torch.randint(0, TINY.vocab_size, (8, TINY.seq_len + 1))
    loss = lm_loss(tiny_model(idx[:, :-1]), idx[:, 1:])
    assert loss.item() == pytest.approx(math.log(TINY.vocab_size), abs=0.05)


def test_param_dict_lists_tied_weight_once(tiny_model: GPT) -> None:
    params = param_dict(tiny_model)

    assert "lm_head.weight" not in params
    assert tiny_model.lm_head.weight is params["tok_emb.weight"]
    assert len({p.data_ptr() for p in params.values()}) == len(params)
    assert len(params) == len(tiny_model.state_dict()) - 1


def test_rejects_sequence_longer_than_seq_len(tiny_model: GPT) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        tiny_model(torch.zeros(1, TINY.seq_len + 1, dtype=torch.long))


def test_config_rejects_indivisible_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=8, seq_len=4, n_layer=1, n_head=3, n_embd=32)
