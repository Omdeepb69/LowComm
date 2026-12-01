from itertools import pairwise

import pytest

from lowcomm.training.schedule import WarmupCosine

SCHEDULE = WarmupCosine(peak_lr=1e-3, warmup_steps=10, total_steps=110, min_ratio=0.1)


def test_warmup_rises_linearly_to_peak() -> None:
    assert SCHEDULE(0) == pytest.approx(1e-4)
    assert SCHEDULE(9) == pytest.approx(1e-3)


def test_decays_monotonically_to_min_and_stays_there() -> None:
    lrs = [SCHEDULE(s) for s in range(10, 200)]
    assert all(a >= b for a, b in pairwise(lrs))
    assert SCHEDULE(10) == pytest.approx(1e-3)
    assert SCHEDULE(110) == pytest.approx(1e-4)
    assert SCHEDULE(10_000) == pytest.approx(1e-4)


@pytest.mark.parametrize(
    ("warmup", "total", "min_ratio"), [(20, 10, 0.1), (-1, 10, 0.1), (0, 10, 1.5)]
)
def test_rejects_invalid_settings(warmup: int, total: int, min_ratio: float) -> None:
    with pytest.raises(ValueError):
        WarmupCosine(peak_lr=1e-3, warmup_steps=warmup, total_steps=total, min_ratio=min_ratio)


def test_rejects_negative_step() -> None:
    with pytest.raises(ValueError):
        SCHEDULE(-1)
