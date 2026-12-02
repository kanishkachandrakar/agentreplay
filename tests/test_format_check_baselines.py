"""Tests for the format check on baseline attempts. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pandas as pd
import pytest

from agentreplay.agent import run_agent
from agentreplay import data
from scripts.format_check_baselines import (compare, outside_split, routing_counts, run_checks, table,
                                            with_format_check)


class ScriptedLLM:
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []
        self.options = {}

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        return self.replies.pop(0), {"prompt_tokens": 100, "completion_tokens": 10}


class NoCalls:
    model = "no-calls"
    options = {}

    def chat(self, messages):
        raise AssertionError("this LLM must not be called")


def code(src):
    return f"step\n```python\n{src}\n```"


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "temps.csv"
    pd.DataFrame({"temp_c": [10.0, 20.0, 30.0]}).to_csv(path, index=False)
    return {"id": 1, "file_name": "temps.csv", "level": "easy", "concepts": [], "csv_path": str(path),
            "question": "Mean temperature in Fahrenheit?", "constraints": "Convert C to F.",
            "format": "@mean_f[value]", "gold": {"mean_f": "68.0"}}


def attempt(task, final, printed="print(df.temp_c.mean() * 9 / 5 + 32)"):
    llm = ScriptedLLM([code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})\n{printed}"),
                       f"FINAL ANSWER: {final}"])
    return run_agent(task, llm)


def write_baseline(base, method, task, attempts):
    """attempts: list of (final answer, correct, printed code) for attempts 1, 2, ..."""
    (base / method).mkdir(parents=True, exist_ok=True)
    with open(base / f"{method}.jsonl", "w") as f:
        for n, (final, correct, printed) in enumerate(attempts, 1):
            trace = attempt(task, final, printed)
            json.dump(trace, open(base / method / f"trace_{task['id']}_a{n}.json", "w"))
            f.write(json.dumps({"task_id": task["id"], "attempt": n, "seed": n, "method": method,
                                "orig_failure_type": "bad_format", "correct": correct,
                                "final_answer": final, "tokens": 1000, "completion_tokens": 100,
                                "llm_calls": 2, "tool_calls": 1, "steps": 1, "seconds": 5.0,
                                "harness_error": None}) + "\n")


def test_format_only_answer_is_repaired_and_counted(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [
        ("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)"),  # format-only failure
        ("@mean_f[20.0]", False, "print(df.temp_c.mean())"),                  # well-formed, wrong value
        ("@mean_f[68.0]", True, "print(df.temp_c.mean() * 9 / 5 + 32)"),      # correct: not checked
    ])
    teacher = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    run_checks("restart", str(tmp_path), {1: task}, teacher, log=lambda *_: None)
    assert len(teacher.prompts) == 1  # only the format-only attempt reached the teacher
    rows = [json.loads(x) for x in open(tmp_path / "restart_format_check.jsonl")]
    assert [(r["attempt"], r["reason"], r["correct_after"]) for r in rows] == [
        (1, "format_only", True), (2, "well_formed", False)]
    assert rows[0]["repaired_answer"] == "@mean_f[68.0]" and rows[0]["teacher_calls"] == 1

    res = compare(str(tmp_path), ["restart"])["restart"]
    assert res["without_format_check"]["recovery_attempt_1"] == 0.0
    assert res["with_format_check"]["recovery_attempt_1"] == 1.0
    assert res["without_format_check"]["mean_single_attempt_recovery"] == round(1 / 3, 3)
    assert res["with_format_check"]["mean_single_attempt_recovery"] == round(2 / 3, 3)
    # the teacher's 110 tokens are added to attempt 1 only: (1110 + 1000 + 1000) / 3
    assert res["with_format_check"]["mean_cost_per_attempt"]["tokens"] == round(3110 / 3, 3)
    fc = res["format_check"]
    assert fc["routed_to_final_repair"] == 1 and fc["recovered_by_format_check"] == 1
    assert fc["teacher_tokens"] == 110 and fc["failed_attempts_unchecked"] == 0
    assert "restart" in table(compare(str(tmp_path), ["restart"]))


def test_gold_never_reaches_the_teacher(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)")])
    teacher = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    task_other_gold = {**task, "gold": {"mean_f": "99.9"}}
    run_checks("restart", str(tmp_path), {1: task_other_gold}, teacher, log=lambda *_: None)
    assert "99.9" not in json.dumps(teacher.prompts)


def test_checks_resume_without_new_model_calls(task, tmp_path):
    write_baseline(tmp_path, "error_only", task, [("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)")])
    run_checks("error_only", str(tmp_path), {1: task}, ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"]),
               log=lambda *_: None)
    run_checks("error_only", str(tmp_path), {1: task}, NoCalls(), log=lambda *_: None)  # nothing left to do
    assert len(open(tmp_path / "error_only_format_check.jsonl").readlines()) == 1


def test_harness_errors_are_retried(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)")])

    class Broken(NoCalls):
        def chat(self, messages):
            raise ConnectionError("Ollama is not running")
    run_checks("restart", str(tmp_path), {1: task}, Broken(), log=lambda *_: None)
    assert compare(str(tmp_path), ["restart"])["restart"]["format_check"]["failed_attempts_unchecked"] == 1
    run_checks("restart", str(tmp_path), {1: task}, ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"]), log=lambda *_: None)
    res = compare(str(tmp_path), ["restart"])["restart"]
    assert res["format_check"]["failed_attempts_unchecked"] == 0 and res["with_format_check"]["recovery_attempt_1"] == 1.0


def test_unchecked_attempts_are_reported(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)")])
    rows = [json.loads(x) for x in open(tmp_path / "restart.jsonl")]
    rows_with, unchecked = with_format_check(rows, [])
    assert unchecked == 1 and rows_with[0]["correct"] is False
    assert "not checked yet" in table(compare(str(tmp_path), ["restart"]))


def test_routing_counts_make_no_model_calls(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [
        ("The mean is 68.0", False, "print(df.temp_c.mean() * 9 / 5 + 32)"),
        ("@mean_f[20.0]", False, "print(df.temp_c.mean())"),
        ("The mean is 50", False, "print(df.temp_c.mean())"),  # 50 was never printed
    ])
    assert routing_counts(str(tmp_path), "restart", {1: task}) == {
        "format_only": 1, "well_formed": 1, "not_format_only": 1}


def test_missing_trace_stops_with_a_clear_message(task, tmp_path):
    write_baseline(tmp_path, "restart", task, [("The mean is 68.0", False, "print(1)")])
    (tmp_path / "restart" / "trace_1_a1.json").unlink()
    with pytest.raises(FileNotFoundError, match="Drive copy"):
        run_checks("restart", str(tmp_path), {1: task}, NoCalls(), log=lambda *_: None)


def test_teacher_seconds_are_added_to_the_attempt_with_format_check():
    attempts = [{"task_id": 1, "attempt": 1, "correct": False, "tokens": 100, "completion_tokens": 10,
                 "llm_calls": 2, "seconds": 30.0, "harness_error": None},
                {"task_id": 2, "attempt": 1, "correct": False, "tokens": 100, "completion_tokens": 10,
                 "llm_calls": 2, "seconds": 20.0, "harness_error": None}]
    checks = [{"task_id": 1, "attempt": 1, "teacher_prompt_tokens": 50, "teacher_completion_tokens": 5,
               "teacher_calls": 1, "teacher_seconds": 4.5, "correct_after": True, "harness_error": None},
              {"task_id": 2, "attempt": 1, "teacher_calls": 0, "correct_after": False, "harness_error": None}]
    rows, _ = with_format_check(attempts, checks)
    assert [(r["seconds"], r["llm_calls"], r["correct"]) for r in rows] == [(34.5, 3, True), (20.0, 2, False)]


def test_outside_split_names_tasks_from_the_other_split():
    names = {s: next(f"t{i}.csv" for i in range(1000) if data.split_of(f"t{i}.csv") == s) for s in ("dev", "heldout")}
    tasks = {1: {"file_name": names["dev"]}, 2: {"file_name": names["heldout"]}}
    rows = [{"task_id": 1}, {"task_id": 2}, {"task_id": 2}]
    assert outside_split(rows, tasks, "dev") == [2]
    assert outside_split(rows, tasks, "heldout") == [1]
