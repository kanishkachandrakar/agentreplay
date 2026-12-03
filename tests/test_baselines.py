"""Tests for the RQ1 baselines. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pandas as pd
import pytest

from agentreplay import baselines, data
from agentreplay.agent import initial_messages, run_agent
from agentreplay.baselines import ending_note, run_baseline, sampling_llm
from scripts.run_baselines import (load_failed_traces, resolve_model, run_attempts, select_failed_tasks,
                                   summarize)


class ScriptedLLM:
    """Stands in for Qwen: returns pre-written replies in order and records every prompt."""
    model = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        return self.replies.pop(0), {"prompt_tokens": 10, "completion_tokens": 5}


def code(src, thought="step"):
    return f"{thought}\n```python\n{src}\n```"


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "temps.csv"
    pd.DataFrame({"temp_c": [10.0, 20.0, 30.0]}).to_csv(path, index=False)
    return {"id": 1, "file_name": "temps.csv", "level": "easy", "concepts": ["Summary Statistics"],
            "csv_path": str(path), "question": "Mean temperature in Fahrenheit?",
            "constraints": "Convert Celsius to Fahrenheit.", "format": "@mean_f[value]",
            "gold": {"mean_f": "68.0"}}


def failed_trace(task):
    """A scored pilot-style trace: step 1 forgets the unit conversion, so the answer is wrong."""
    llm = ScriptedLLM([
        code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})\nprint(df.shape)"),
        code("m = df.temp_c.mean()\nprint(m)"),
        "FINAL ANSWER: @mean_f[20.0]",
    ])
    trace = run_agent(task, llm)
    trace.update({"model": "qwen3:8b", "correct": False, "per_answer": {"mean_f": False},
                  "predicted": {"mean_f": "20.0"}, "failure_type": "wrong_value"})
    return trace


def solve(task):
    return [code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})\n"
                 "print(df.temp_c.mean() * 9 / 5 + 32)"),
            "FINAL ANSWER: @mean_f[68.0]"]


# ---- restart -------------------------------------------------------------------------------

def test_restart_sees_only_the_task(task):
    llm = ScriptedLLM(solve(task))
    trace = run_baseline("restart", task, llm)
    assert llm.prompts[0] == initial_messages(task)
    assert trace["steps"][0]["step"] == 0 and trace["final_answer"] == "@mean_f[68.0]"
    assert trace["baseline"] == {"method": "restart", "note": None}


def test_restart_uses_a_clean_executor(task):
    failed_trace(task)  # defines `m` in its own executor
    trace = run_baseline("restart", task, ScriptedLLM([code("print(m)"), "FINAL ANSWER: @mean_f[0]"]))
    assert "NameError" in trace["steps"][0]["error"]


def test_cost_is_counted(task):
    trace = run_baseline("restart", task, ScriptedLLM(solve(task)))
    assert trace["cost"] == {"llm_calls": 2, "prompt_tokens": 20, "completion_tokens": 10, "tool_calls": 1}
    assert trace["tokens"] == 30


# ---- error_only ----------------------------------------------------------------------------

def test_error_only_prompt_has_the_ending_but_no_steps_or_gold(task):
    llm = ScriptedLLM(solve(task))
    run_baseline("error_only", task, llm, failed_trace(task))
    prompt = llm.prompts[0]
    assert len(prompt) == 2 and prompt[0] == initial_messages(task)[0]
    user = prompt[1]["content"]
    assert user.startswith(initial_messages(task)[1]["content"])
    assert "marked incorrect" in user and "@mean_f[20.0]" in user
    assert "df.temp_c.mean()" not in user and "(3, 1)" not in user  # no step code or output
    assert "68" not in user  # no gold


def test_note_ignores_gold_and_scores(task):
    trace = failed_trace(task)
    note = ending_note(trace)
    trace.update({"per_answer": {"mean_f": True}, "predicted": {"mean_f": "68.0"}, "correct": None})
    assert ending_note(trace) == note
    # Two tasks that differ only in their gold answer get identical prompts.
    other = {**task, "gold": {"mean_f": "99.9"}}
    a, b = ScriptedLLM(solve(task)), ScriptedLLM(solve(task))
    run_baseline("error_only", task, a, failed_trace(task))
    run_baseline("error_only", other, b, failed_trace(task))
    assert a.prompts[0] == b.prompts[0]


def test_note_for_a_run_that_hit_the_step_limit(task):
    llm = ScriptedLLM([code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})")]
                      + [code("print(df.nonexistent)")] * 7)
    trace = run_agent(task, llm, max_steps=8)
    note = ending_note(trace)
    assert "used all 8 steps" in note
    assert "AttributeError" in note and "nonexistent" in note


def test_note_for_an_unreadable_answer(task):
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is about 20 degrees."
    note = ending_note(trace)
    assert "could not be read in the required format" in note and "about 20 degrees" in note


def test_error_only_refuses_bad_inputs(task):
    trace = failed_trace(task)
    with pytest.raises(ValueError):
        run_baseline("error_only", task, ScriptedLLM([]))
    with pytest.raises(ValueError):
        run_baseline("error_only", {**task, "id": 2}, ScriptedLLM([]), trace)
    with pytest.raises(ValueError):
        run_baseline("error_only", task, ScriptedLLM([]), {**trace, "correct": True})
    with pytest.raises(ValueError):
        run_baseline("resample", task, ScriptedLLM([]))


# ---- model settings ------------------------------------------------------------------------

def test_sampling_llm_keeps_the_model_and_changes_only_decoding():
    llm = sampling_llm(seed=3)
    assert llm.model == "qwen3:8b"
    assert llm.options == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                           "num_ctx": 8192, "seed": 3}


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def fake_ollama(monkeypatch, digest):
    def get(url, timeout, headers=None):
        if url.endswith("/api/tags"):
            return FakeResponse({"models": [{"name": "qwen3:8b", "model": "qwen3:8b", "digest": digest}]})
        return FakeResponse({"version": "0.9.0"})
    monkeypatch.setattr(baselines.requests, "get", get)


def test_check_model_accepts_the_frozen_id(monkeypatch):
    fake_ollama(monkeypatch, "500a1f067a9f" + "0" * 52)
    digest, version = baselines.check_model()
    assert digest.startswith("500a1f067a9f") and version == "0.9.0"


def test_check_model_rejects_another_id(monkeypatch):
    fake_ollama(monkeypatch, "123456789abc" + "0" * 52)
    with pytest.raises(RuntimeError, match="frozen ID"):
        baselines.check_model()


# ---- runner --------------------------------------------------------------------------------

def make_scripted(task_by_id, good_seed):
    """Factory: the attempt with `good_seed` solves the task, every other attempt answers 0."""
    def make(seed):
        class PerTask(ScriptedLLM):
            def chat(self, messages):
                if not self.replies:
                    tid = int(messages[1]["content"].split("#")[1].split()[0])
                    self.replies = solve(task_by_id[tid]) if seed == good_seed else ["FINAL ANSWER: @mean_f[0]"]
                return super().chat(messages)
        return PerTask([])
    return make


def two_tasks(task):
    t1 = {**task, "id": 1, "question": "#1 " + task["question"]}
    t2 = {**task, "id": 2, "question": "#2 " + task["question"]}
    return [t1, t2], {1: t1, 2: t2}


def test_runner_is_attempt_major_and_summarizes(task, tmp_path):
    tasks, by_id = two_tasks(task)
    s = run_attempts("restart", tasks, 2, make_scripted(by_id, good_seed=2), str(tmp_path),
                     orig_types={1: "wrong_value", 2: "bad_format"}, log=lambda *_: None)
    rows = [json.loads(x) for x in open(tmp_path / "restart.jsonl")]
    assert [(r["task_id"], r["attempt"], r["seed"]) for r in rows] == [(1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 2, 2)]
    assert [r["correct"] for r in rows] == [False, False, True, True]
    assert s["recovery_attempt_1"] == 0.0 and s["recovery_within_k"] == {1: 0.0, 2: 1.0}
    assert s["mean_single_attempt_recovery"] == 0.5
    assert s["recovery_within_k_by_orig_failure_type"]["bad_format"] == {"n": 1, "recovered": 1}
    assert (tmp_path / "restart" / "trace_2_a2.json").exists()
    assert json.load(open(tmp_path / "restart_summary.json"))["complete_attempts"] == 2


def test_runner_resumes_and_retries_harness_errors(task, tmp_path):
    tasks, by_id = two_tasks(task)
    run_attempts("restart", tasks, 1, make_scripted(by_id, good_seed=1), str(tmp_path), log=lambda *_: None)
    with open(tmp_path / "restart.jsonl", "a") as f:  # a crashed attempt 2 for task 1
        f.write(json.dumps({"task_id": 1, "attempt": 2, "harness_error": "boom", "correct": None}) + "\n")
    s = run_attempts("restart", tasks, 3, make_scripted(by_id, good_seed=1), str(tmp_path), log=lambda *_: None)
    rows = [json.loads(x) for x in open(tmp_path / "restart.jsonl")]
    finished = [(r["task_id"], r["attempt"]) for r in rows if r.get("harness_error") is None]
    assert sorted(finished) == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
    assert s["complete_attempts"] == 3 and s["unresolved_harness_errors"] == 0


def test_runner_stops_after_repeated_harness_errors(task, tmp_path):
    tasks = [{**task, "id": i} for i in range(1, 6)]

    def broken(seed):
        raise ConnectionError("Ollama is not running")
    s = run_attempts("restart", tasks, 1, broken, str(tmp_path), log=lambda *_: None)
    rows = [json.loads(x) for x in open(tmp_path / "restart.jsonl")]
    assert len(rows) == 3 and all(r["harness_error"] for r in rows)
    assert s["n_tasks"] == 0 and s["unresolved_harness_errors"] == 3


def test_summarize_with_no_rows():
    assert summarize([])["n_tasks"] == 0


# ---- task selection ------------------------------------------------------------------------

def file_in(split):
    return next(f"t{i}.csv" for i in range(1000) if data.split_of(f"t{i}.csv") == split)


def test_select_failed_tasks_keeps_dev_failures_only():
    qs = [{"id": i, "file_name": file_in("dev"), "level": "easy"} for i in (1, 2, 3)]
    summary = {"per_task": [{"task_id": 1, "correct": False, "failure_type": "wrong_value"},
                            {"task_id": 2, "correct": True, "failure_type": "correct"},
                            {"task_id": 3, "correct": False, "failure_type": "bad_format"}]}
    tasks, orig = select_failed_tasks(summary, qs)
    assert [t["id"] for t in tasks] == [1, 3] and orig == {1: "wrong_value", 3: "bad_format"}
    qs[2]["file_name"] = file_in("heldout")
    with pytest.raises(ValueError, match="held-out"):
        select_failed_tasks(summary, qs)


def test_load_failed_traces_reports_missing_files(task, tmp_path):
    with open(tmp_path / "trace_1.json", "w") as f:
        json.dump(failed_trace(task), f)
    assert load_failed_traces(str(tmp_path), [task], "qwen3:8b")[1]["task_id"] == 1
    with pytest.raises(FileNotFoundError, match=r"\[2\]"):
        load_failed_traces(str(tmp_path), [task, {**task, "id": 2}], "qwen3:8b")


# ---- teacher_restart -----------------------------------------------------------------------

def test_teacher_restart_sees_only_the_task(task):
    llm = ScriptedLLM(solve(task))
    trace = run_baseline("teacher_restart", task, llm)
    assert llm.prompts[0] == initial_messages(task)
    assert trace["baseline"] == {"method": "teacher_restart", "note": None}
    assert trace["final_answer"] == "@mean_f[68.0]"


def test_each_method_has_its_frozen_model():
    assert baselines.METHOD_MODELS["teacher_restart"] == {"model": "qwen3:14b", "id": "bdbd181c33f2"}
    assert resolve_model("restart") == ("qwen3:8b", "500a1f067a9f")
    assert resolve_model("error_only") == ("qwen3:8b", "500a1f067a9f")
    assert resolve_model("teacher_restart") == ("qwen3:14b", "bdbd181c33f2")
    assert resolve_model("teacher_restart", "qwen3:14b") == ("qwen3:14b", "bdbd181c33f2")
    assert resolve_model("restart", "other:7b", "abc") == ("other:7b", "abc")
    with pytest.raises(SystemExit, match="pass --expected_id"):
        resolve_model("restart", "other:7b")


def test_teacher_uses_the_same_sampling_as_restart():
    worker, teacher = sampling_llm(seed=2), sampling_llm("qwen3:14b", seed=2)
    assert teacher.model == "qwen3:14b" and teacher.options == worker.options


def test_teacher_restart_rows_go_to_their_own_file(task, tmp_path):
    tasks, by_id = two_tasks(task)
    run_attempts("restart", tasks, 1, make_scripted(by_id, good_seed=1), str(tmp_path), log=lambda *_: None)
    s = run_attempts("teacher_restart", tasks, 1, make_scripted(by_id, good_seed=1), str(tmp_path),
                     log=lambda *_: None)
    assert s["n_tasks"] == 2  # not skipped as already done by restart
    rows = [json.loads(x) for x in open(tmp_path / "teacher_restart.jsonl")]
    assert {r["method"] for r in rows} == {"teacher_restart"}
    assert (tmp_path / "teacher_restart" / "trace_1_a1.json").exists()


def test_select_failed_tasks_for_heldout_only_when_asked():
    qs = [{"id": i, "file_name": file_in("heldout"), "level": "easy"} for i in (1, 2)]
    summary = {"per_task": [{"task_id": 1, "correct": False, "failure_type": "wrong_value"},
                            {"task_id": 2, "correct": False, "failure_type": "bad_format"}]}
    with pytest.raises(ValueError, match="held-out split, not dev"):
        select_failed_tasks(summary, qs)                 # dev is the default
    tasks, orig = select_failed_tasks(summary, qs, "heldout")
    assert [t["id"] for t in tasks] == [1, 2] and orig == {1: "wrong_value", 2: "bad_format"}
    qs[1]["file_name"] = file_in("dev")
    with pytest.raises(ValueError, match="dev split, not held-out"):
        select_failed_tasks(summary, qs, "heldout")
