"""The batch runner (scripts/run_graph.py) against the graph. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json
import re

import pytest

from agentreplay import graph as g
from scripts.run_graph import (check_config, extend_config, extend_states, run_batch, sample_harm_tasks, select_tasks,
                               write_results)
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


def _run(n_correct=10, n_failed=5):
    """A run whose tasks alternate correct/failed until one kind runs out."""
    per_task, ids = [], list(range(100, 100 + n_correct + n_failed))
    for i, tid in enumerate(ids):
        per_task.append({"task_id": tid, "correct": i % 2 == 0 if i < 2 * min(n_correct, n_failed)
                         else n_correct > n_failed})
    return {"per_task": per_task}, [{"id": tid} for tid in ids]


def test_harm_sample_keeps_every_failure_and_n_correct_in_run_order():
    summary, tasks = _run()
    out, ids = sample_harm_tasks(tasks, summary, 4, seed=0)
    failed = [t["task_id"] for t in summary["per_task"] if not t["correct"]]
    correct = {t["task_id"] for t in summary["per_task"] if t["correct"]}
    assert len(ids) == 4 and set(ids) <= correct and ids == sorted(ids)
    assert {t["id"] for t in out} == set(failed) | set(ids)
    assert [t["id"] for t in out] == [t["id"] for t in tasks if t["id"] in set(failed) | set(ids)]


def test_harm_sample_is_fixed_by_the_seed_and_ignores_run_order():
    summary, tasks = _run()
    _, a = sample_harm_tasks(tasks, summary, 4, seed=0)
    _, b = sample_harm_tasks(list(reversed(tasks)), summary, 4, seed=0)
    assert a == b
    others = {tuple(sample_harm_tasks(tasks, summary, 4, seed=s)[1]) for s in range(1, 6)}
    assert others - {tuple(a)}  # another seed gives another draw


def test_harm_sample_edges():
    summary, tasks = _run(n_correct=10, n_failed=5)
    out, ids = sample_harm_tasks(tasks, summary, 0)
    assert ids == [] and len(out) == 5
    out, ids = sample_harm_tasks(tasks, summary, 10)
    assert len(ids) == 10 and len(out) == 15
    with pytest.raises(ValueError):
        sample_harm_tasks(tasks, summary, 11)


def test_resume_refuses_a_different_harm_sample(tmp_path):
    base = {"mode": "harm", "attempt_cap": 1, "harm_sample": 50, "harm_seed": 0, "harm_sample_ids": [1, 2]}
    check_config(str(tmp_path), base)
    assert json.loads((tmp_path / "run_config.json").read_text())["harm_sample_ids"] == [1, 2]
    check_config(str(tmp_path), base)  # same settings resume
    with pytest.raises(SystemExit):
        check_config(str(tmp_path), {**base, "harm_seed": 1, "harm_sample_ids": [1, 3]})


def test_old_run_configs_count_as_format_check_on(tmp_path):
    base = {"mode": "oracle", "attempt_cap": 1}
    check_config(str(tmp_path), base)  # written without format_check, as before the flag
    check_config(str(tmp_path), {**base, "format_check": True})
    with pytest.raises(SystemExit):
        check_config(str(tmp_path), {**base, "format_check": False})


def test_batch_runner_passes_no_format_check_to_new_states(tasks, traces, tmp_path):
    states = run_batch(tasks, traces, scripted(), "oracle", 1, str(tmp_path), log=lambda *a: None,
                       format_check=False)
    assert all(s["format_check"] is False for s in states.values())
    _, summary = write_results(tasks, states, "oracle", str(tmp_path))
    assert summary["format_check"] is False


@pytest.mark.parametrize("mode", ["oracle", "harm"])
def test_extending_a_cap1_run_equals_a_fresh_cap3_run(tasks, traces, tmp_path, mode):
    fresh = run_batch(tasks, traces, scripted(), mode, 3, str(tmp_path / "cap3"), log=lambda *_: None)
    run_batch(tasks, traces, scripted(), mode, 1, str(tmp_path / "cap1"), log=lambda *_: None)
    out = str(tmp_path / "ext")
    counts = extend_states(str(tmp_path / "cap1"), out, tasks, 3)
    if mode == "oracle":  # A recovered at attempt 1, C abstained; B and D go on to attempt 2
        assert counts == {"copied": 4, "continued": 2}
    extended = run_batch(tasks, traces, scripted(), mode, 3, out, log=lambda *_: None)
    assert {k: comparable(v) for k, v in extended.items()} == {k: comparable(v) for k, v in fresh.items()}


def test_extending_makes_no_attempt_1_or_diagnosis_calls(tasks, traces, tmp_path):
    run_batch(tasks, traces, scripted(), "oracle", 1, str(tmp_path / "cap1"), log=lambda *_: None)
    extend_states(str(tmp_path / "cap1"), str(tmp_path / "ext"), tasks, 3)
    lines = []
    calls = []

    class Recording(Teacher):
        def __init__(self, attempt):
            calls.append(attempt)
            super().__init__(attempt)
    models = g.Models(diagnosers=[(NoCalls(), "forward")] * 3, teacher=Recording, worker=Worker(), vote=fake_vote)
    run_batch(tasks, traces, models, "oracle", 3, str(tmp_path / "ext"), log=lines.append)
    assert not any(line.startswith(("diagnose", "vote")) and "0 to run" not in line for line in lines)
    assert calls and set(calls) <= {2, 3}
    # Resuming copies nothing again.
    assert extend_states(str(tmp_path / "cap1"), str(tmp_path / "ext"), tasks, 3) == {"kept": 4}


def test_extend_refuses_unfinished_or_mismatched_runs(tasks, traces, tmp_path):
    src = tmp_path / "cap1"
    run_batch(tasks, traces, scripted(Flaky(99)), "oracle", 1, str(src), log=lambda *_: None)
    with pytest.raises(SystemExit, match="not finished"):
        extend_states(str(src), str(tmp_path / "ext"), tasks, 3)
    with pytest.raises(SystemExit, match="no run_config"):
        extend_config(str(src), {})
    base = {"mode": "oracle", "attempt_cap": 1, "split": "dev", "teacher_digest": "aaa", "ollama_version": "0.40.16"}
    check_config(str(src), base)
    assert extend_config(str(src), {**base, "attempt_cap": 3, "extend_from": str(src)}) == "0.40.16"
    with pytest.raises(SystemExit, match="different settings"):
        extend_config(str(src), {**base, "attempt_cap": 3, "teacher_digest": "bbb"})
    with pytest.raises(SystemExit, match="no state for task"):
        extend_states(str(tmp_path / "empty"), str(tmp_path / "ext2"), tasks, 3)


def _records(state):
    """Every model-calling record of a state: diagnoses, then each attempt's repairs and replays."""
    recs = [("diagnosis", d) for d in state["diagnoses"]]
    for a in state["attempts"]:
        recs += [("repair", a[k]) for k in ("fix", "format_fix") if a.get(k)]
        recs += [("replay", a[k]) for k in ("replay", "format_replay") if a.get(k)]
    return recs


def test_outcomes_record_seconds_llm_calls_and_tool_calls(tasks, traces, tmp_path):
    states = run_batch(tasks, traces, scripted(), "oracle", 3, str(tmp_path), log=lambda *_: None)
    rows, s = write_results(tasks, states, "oracle", str(tmp_path))
    for row in rows:
        recs = _records(states[row["task_id"]])
        for phase in ("diagnosis", "repair", "replay"):
            assert row["llm_calls"][phase] == sum(r["llm_calls"] for p, r in recs if p == phase)
            assert isinstance(row["seconds"][phase], float)
        assert row["llm_calls"]["total"] == sum(row["llm_calls"][p] for p in ("diagnosis", "repair", "replay"))
        assert row["llm_calls"]["diagnosis"] >= 3
        executed = sum(st["code"] is not None for a in states[row["task_id"]]["attempts"] if a.get("trace")
                       and a["fix"]["kind"] == "code" for st in a["trace"]["steps"])
        assert row["tool_calls"] == executed
    by_id = {r["task_id"]: r for r in rows}
    assert by_id[3]["tool_calls"] == 0 and by_id[3]["llm_calls"]["repair"] == 0  # abstained at the vote
    assert by_id[4]["tool_calls"] > by_id[1]["tool_calls"] > 0  # three replays against one
    for key in ("mean_llm_calls", "mean_seconds"):
        assert set(s[key]) == {"diagnosis", "repair", "replay", "total"}
    assert s["mean_tool_calls"] == round(sum(r["tool_calls"] for r in rows) / len(rows), 3)


def test_states_without_seconds_give_no_time_rather_than_a_wrong_one(tasks, traces, tmp_path):
    states = run_batch(tasks, traces, scripted(), "oracle", 1, str(tmp_path), log=lambda *_: None)
    old = json.loads(json.dumps(states[1]))
    old["diagnoses"] = [{k: v for k, v in d.items() if k != "seconds"} for d in old["diagnoses"]]
    row = g.outcome(old)
    assert row["seconds"]["diagnosis"] is None and row["seconds"]["total"] is None
    assert row["seconds"]["repair"] is not None
    (tmp_path / "old").mkdir()
    _, s = write_results(tasks[:1], {1: old}, "oracle", str(tmp_path / "old"))
    assert s["mean_seconds"]["total"] is None and s["mean_llm_calls"]["total"] is not None
