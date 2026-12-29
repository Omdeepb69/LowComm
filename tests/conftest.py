import os
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

WORDS = [
    "[UNK]", "[EOS]",
    "the", "a", "cat", "dog", "sat", "ran", "on", "mat", "fast", "big", "small", "red",
]  # fmt: skip


@pytest.fixture(autouse=True)
def no_personal_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tests must not see the config file or LOWCOMM_ variables of whoever runs them."""
    for name in [n for n in os.environ if n.startswith("LOWCOMM_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("LOWCOMM_HOME", str(tmp_path / "lowcomm-home"))


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised GPT-2 and word-level tokenizer saved locally: a real
    Hugging Face model directory, with no download."""
    path = tmp_path_factory.mktemp("tiny-gpt2")
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.save_pretrained(path)
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(WORDS), n_positions=64, n_embd=32, n_layer=2, n_head=2,
        eos_token_id=WORDS.index("[EOS]"), bos_token_id=WORDS.index("[EOS]"),
    )  # fmt: skip
    GPT2LMHeadModel(config).save_pretrained(path)
    return path
