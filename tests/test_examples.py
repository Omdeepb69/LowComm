"""Every example must keep running as its docstring says, on a pool of its own."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[1] / "examples"

RUNS = {
    "count_primes.py": (["--below", "1000"], "168 primes below 1,000"),
    "monte_carlo.py": (["--paths", "4000"], "price 5."),
    "process_images.py": (["--images", "6", "--batch", "4", "--size", "32"], "(6, 8, 8, 3)"),
    "word_count.py": (["--top", "1"], "words in"),
    "hyperparameter_sweep.py": (["--steps", "20", "--width", "4"], "training diverged"),
    "mixed_hardware.py": (["--copies", "2"], "lab desktop"),
    "retries_and_timeouts.py": ([], "failed  3 attempts  ValueError"),
    "low_communication_training.py": (
        ["--steps", "4", "--inner-steps", "2", "--width", "16", "--eval-every", "2"],
        "done in",
    ),
}
RUN_ELSEWHERE = {"_example.py", "crash_demo.py", "evaluate_llm.py", "resumable_job.py"}


def run(name: str, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, str(EXAMPLES / name), *args],
        capture_output=True, text=True, timeout=120, check=False, encoding="utf-8",
        env=os.environ | {"PYTHONUTF8": "1"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("name", RUNS)
def test_example_runs(name: str) -> None:
    args, expected = RUNS[name]
    assert expected in run(name, *args)


def test_every_example_is_tested() -> None:
    assert {p.name for p in EXAMPLES.glob("*.py")} == RUNS.keys() | RUN_ELSEWHERE


def test_a_stopped_job_carries_on_where_it_was(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert "3 new results" in run("resumable_job.py", "--out", str(out), "--count", "3")
    assert "3 of 5 already done, 2 to go" in run(
        "resumable_job.py", "--out", str(out), "--count", "5"
    )
    assert len(list(out.glob("*.bin"))) == 5


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")
def test_the_crash_demo_loses_nothing() -> None:
    out = run("crash_demo.py", "--tasks", "10", "--kills", "1")
    assert "all 10 done, every result correct: True" in out


def test_data_parallel_training_sends_more(tmp_path: Path) -> None:
    sent = []
    for mode in ([], ["--every-step"]):
        curve = tmp_path / f"curve{len(mode)}.json"
        run("low_communication_training.py", "--steps", "4", "--inner-steps", "4",
            "--width", "16", "--save", str(curve), *mode)  # fmt: skip
        sent.append(json.loads(curve.read_text())[-1]["mb"])
    assert sent[1] > 3 * sent[0]


def test_the_model_evaluation_example(tiny_model_dir: Path) -> None:
    sys.path.insert(0, str(EXAMPLES))
    try:
        import evaluate_llm
    finally:
        sys.path.remove(str(EXAMPLES))
    from lowcomm.connector.errors import BadRequest
    from lowcomm.workloads.inference import InferenceRequest

    # The example loads Hub models only; a local one must still be refused.
    request = InferenceRequest(str(tiny_model_dir), ("the cat",), max_new_tokens=2)
    with pytest.raises(BadRequest, match="local path"):
        evaluate_llm.infer(request.to_bytes())
