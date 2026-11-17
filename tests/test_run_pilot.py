"""Tests for the worker runner (pilot and held-out). No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pandas as pd
import pytest

from agentreplay import data
from scripts.run_pilot import run_split, select

CONFIG = {"model": "qwen3:8b", "model_digest": "500a1f067a9f", "ollama_version": "x", "split": "heldout",
          "seed": 0, "max_steps": 8, "temperature": 0.0}


class Solver:
    """Answers every task in two replies; counts calls. `fail_ids` raise a harness error once."""
    model = "qwen3:8b"

    def __init__(self, fail_ids=()):
        self.calls, self.fail_ids = 0, set(fail_ids)

    def chat(self, messages):
        self.calls += 1
        tid = int(messages[1]["content"].split("#")[1].split()[0])
        if tid in self.fail_ids:
            self.fail_ids.discard(tid)
            raise ConnectionError("Ollama went away")
        if len(messages) == 2:
            return "load\n```python\nprint(1)\n```", {"prompt_tokens": 10, "completion_tokens": 5}
        answer = "@x[1]" if tid % 2 else "@x[2]"  # odd ids correct, even ids wrong
        return f"FINAL ANSWER: {answer}", {"prompt_tokens": 10, "completion_tokens": 5}


def file_in(split, start=0):
    return next(f"t{i}.csv" for i in range(start, 5000) if data.split_of(f"t{i}.csv") == split)


@pytest.fixture
def tasks(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"a": [1]}).to_csv(path, index=False)
    return [{"id": i, "file_name": "t.csv", "level": "easy", "concepts": [], "csv_path": str(path),
             "question": f"#{i} q", "constraints": "", "format": "@x[value]", "gold": {"x": "1"}}
            for i in (1, 2, 3, 4)]


def test_select_takes_one_split_shuffled():
    qs = [{"id": i, "file_name": file_in("dev" if i < 5 else "heldout")} for i in range(10)]
    held = select(qs, "heldout")
    assert sorted(q["id"] for q in held) == [5, 6, 7, 8, 9]
    assert [q["id"] for q in select(qs, "heldout")] == [q["id"] for q in held]  # same seed, same order
    assert len(select(qs, "dev", n=2)) == 2


def test_run_split_writes_traces_and_summary(tasks, tmp_path):
    run_dir = tmp_path / "run"
    s = run_split(tasks, Solver(), str(run_dir), CONFIG, log=lambda *_: None)
    assert s["report"]["n"] == 4 and s["report"]["planned"] == 4 and s["report"]["complete"]
    assert s["report"]["failure_rate"] == 0.5 and s["report"]["split"] == "heldout"
    assert [t["task_id"] for t in s["per_task"]] == [1, 2, 3, 4]
    assert set(s["per_task"][0]) == {"task_id", "level", "correct", "failure_type", "stop_reason",
                                     "tokens", "seconds", "steps"}
    assert json.load(open(run_dir / "summary.json")) == s
    assert (run_dir / "trace_4.json").exists() and (run_dir / "run_config.json").exists()


def test_run_split_resumes_and_retries_harness_errors(tasks, tmp_path):
    run_dir = str(tmp_path / "run")
    s = run_split(tasks, Solver(fail_ids={2}), run_dir, CONFIG, log=lambda *_: None)
    assert s["report"]["n"] == 3 and not s["report"]["complete"]
    solver = Solver()
    s = run_split(tasks, solver, run_dir, CONFIG, log=lambda *_: None)
    assert solver.calls == 2  # only task 2 ran again (two replies)
    assert s["report"]["complete"] and [t["task_id"] for t in s["per_task"]] == [1, 2, 3, 4]


def test_run_split_refuses_mixed_settings(tasks, tmp_path):
    run_dir = str(tmp_path / "run")
    run_split(tasks[:1], Solver(), run_dir, CONFIG, log=lambda *_: None)
    with pytest.raises(SystemExit, match="different settings"):
        run_split(tasks, Solver(), run_dir, {**CONFIG, "split": "dev"}, log=lambda *_: None)
