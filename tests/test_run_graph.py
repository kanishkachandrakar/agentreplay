"""The batch runner (scripts/run_graph.py) against the graph. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json
import re

import pytest

from agentreplay import graph as g
from scripts.run_graph import run_batch, select_tasks, write_results
from tests.test_diagnose import NoCalls, failed_trace, task  # noqa: F401  (fixture)
from tests.test_graph import DIAG, DIAG_STEP1, FIX_RIGHT, FIX_WRONG, Worker, fake_vote


# A scripted fake model whose replies depend only on the prompt (and the teacher's attempt), never
# on call order, so the graph (task by task) and the batch runner (phase by phase) see the same.
# Task "(A)" recovers on attempt 1, "(B)" on attempt 2, "(C)" abstains, "(D)" never recovers.

class Diagnoser:
    model = "fake-diagnoser"

    def chat(self, messages):
        text = messages[-1]["content"]
        reply = DIAG.format(step='"NONE"', cat="budget") if "(C)" in text else DIAG_STEP1
        return reply, {"prompt_tokens": 10, "completion_tokens": 5}


class Teacher:
    model = "fake-teacher"

    def __init__(self, attempt):
        self.attempt = attempt

    def chat(self, messages):
        text = messages[1]["content"]
        wrong = "(D)" in text or ("(B)" in text and self.attempt == 1)
        return (FIX_WRONG if wrong else FIX_RIGHT), {"prompt_tokens": 20, "completion_tokens": 8}


class Flaky(Worker):
    """Worker that raises on its first `n` calls (an Ollama hiccup)."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def chat(self, messages):
        if self.n > 0:
            self.n -= 1
            raise ConnectionError("Ollama went away")
        return super().chat(messages)


def scripted(worker=None):
    return g.Models(diagnosers=[(Diagnoser(), "forward"), (Diagnoser(), "backward"), (Diagnoser(), "forward")],
                    teacher=Teacher, worker=worker or Worker(), vote=fake_vote)


@pytest.fixture
def tasks(task):
    out = []
    for i, tag in enumerate("ABCD", 1):
        t = {**task, "id": i, "question": f"{task['question']} ({tag})"}
        out.append(t)
    return out


@pytest.fixture
def traces(tasks):
    return {t["id"]: failed_trace(t) for t in tasks}


def comparable(state):
    """A state without timings, the inputs and the batch runner's bookkeeping, as JSON would store it."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("seconds", "timestamp")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    return strip(json.loads(json.dumps({k: v for k, v in state.items() if k not in ("task", "trace", "next")})))


@pytest.mark.parametrize("mode", ["oracle", "harm"])
def test_graph_and_batch_runner_give_identical_results(tasks, traces, tmp_path, mode):
    by_graph = {t["id"]: g.run_task(t, traces[t["id"]], scripted(), mode, attempt_cap=3) for t in tasks}
    by_batch = run_batch(tasks, traces, scripted(), mode, 3, str(tmp_path), log=lambda *_: None)
    for t in tasks:
        assert comparable(by_batch[t["id"]]) == comparable(by_graph[t["id"]])
    if mode == "oracle":
        statuses = {tid: s["status"] for tid, s in by_graph.items()}
        assert statuses == {1: "recovered", 2: "recovered", 3: "abstained", 4: "cap_reached"}
        assert [len(by_graph[i]["attempts"]) for i in (1, 2, 3, 4)] == [1, 2, 0, 3]


def test_batch_runs_phase_by_phase(tasks, traces, tmp_path):
    lines = []
    run_batch(tasks, traces, scripted(), "oracle", 3, str(tmp_path), log=lines.append)
    phases = [line.split(":")[0] for line in lines]
    assert phases == ["diagnose 1/3 (fake-diagnoser, forward)", "diagnose 2/3 (fake-diagnoser, backward)",
                      "diagnose 3/3 (fake-diagnoser, forward)", "vote", "repair", "replay", "check",
                      "repair", "replay", "check", "repair", "replay", "check"]
    assert lines[4] == "repair: 3 tasks ({'attempt 1': 3})"  # task C abstained at the vote


def test_resume_after_a_harness_error_gives_the_same_results(tasks, traces, tmp_path):
    clean = run_batch(tasks, traces, scripted(), "oracle", 3, str(tmp_path / "clean"), log=lambda *_: None)
    out = str(tmp_path / "flaky")
    first = run_batch(tasks, traces, scripted(Flaky(1)), "oracle", 3, out, log=lambda *_: None)
    assert any(s["next"] != g.END for s in first.values())  # one task stopped at its replay
    resumed = run_batch(tasks, traces, scripted(), "oracle", 3, out, log=lambda *_: None)
    assert {k: comparable(v) for k, v in resumed.items()} == {k: comparable(v) for k, v in clean.items()}
    # A finished run makes no model calls when run again.
    nothing = g.Models(diagnosers=[(NoCalls(), "forward")] * 3, teacher=lambda n: NoCalls(), worker=NoCalls(),
                       vote=fake_vote)
    again = run_batch(tasks, traces, nothing, "oracle", 3, out, log=lambda *_: None)
    assert {k: comparable(v) for k, v in again.items()} == {k: comparable(v) for k, v in clean.items()}


def test_stops_after_three_harness_errors_in_a_row(tasks, traces, tmp_path):
    lines = []
    states = run_batch(tasks, traces, scripted(Flaky(99)), "oracle", 3, str(tmp_path), log=lines.append)
    assert any(line.startswith("Stopping: 3 harness errors") for line in lines)
    assert all(s["next"] in ("replay", g.END) for s in states.values())


def test_results_oracle_and_harm(tasks, traces, tmp_path):
    states = run_batch(tasks, traces, scripted(), "oracle", 3, str(tmp_path / "o"), log=lambda *_: None)
    _, s = write_results(tasks, states, "oracle", str(tmp_path / "o"))
    assert (s["recovered"], s["recovered_by_attempt_1"], s["recovered_at_attempt"]) == (2, 1, {"1": 1, "2": 1})
    assert s["recovered_task_ids"] == [1, 2] and s["statuses"]["abstained"] == 1
    states = run_batch(tasks, traces, scripted(), "harm", 1, str(tmp_path / "h"), log=lambda *_: None)
    rows, s = write_results(tasks, states, "harm", str(tmp_path / "h"))
    assert (s["correct_before"], s["fixed"], s["broken"], s["fixed_task_ids"]) == (0, 1, 0, [1])
    assert all("recovered" not in r for r in rows)


def test_select_tasks_by_mode_and_split():
    qs = [{"id": 1, "file_name": "a.csv"}, {"id": 2, "file_name": "a.csv"}]
    summary = {"per_task": [{"task_id": 1, "correct": True}, {"task_id": 2, "correct": False}]}
    from agentreplay import data
    split = data.split_of("a.csv")
    assert [t["id"] for t in select_tasks(summary, qs, split, "oracle")] == [2]
    assert [t["id"] for t in select_tasks(summary, qs, split, "harm")] == [1, 2]
    other = "heldout" if split == "dev" else "dev"
    with pytest.raises(ValueError):
        select_tasks(summary, qs, other, "oracle")
