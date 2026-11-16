"""Tests for the diagnoser, repair and the run_repair runner. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pandas as pd
import pytest

from agentreplay.agent import run_agent
from agentreplay.diagnose import (diagnose, diagnosis_messages, extract_answer, extract_code,
                                  find_json, parse_diagnosis, render_trace, repair, replay_kwargs)
from agentreplay.replay import replay
from agentreplay.scoring import score
from scripts.run_repair import run, summarize


class ScriptedLLM:
    """Stands in for Qwen: returns pre-written replies in order and records every prompt."""
    model = "scripted"

    def __init__(self, replies, prompt_tokens=10, num_ctx=None):
        self.replies = list(replies)
        self.prompts = []
        self.prompt_tokens = prompt_tokens
        self.options = {"num_ctx": num_ctx} if num_ctx else {}

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        return self.replies.pop(0), {"prompt_tokens": self.prompt_tokens, "completion_tokens": 5}


class NoCalls:
    model = "no-calls"

    def chat(self, messages):
        raise AssertionError("this LLM must not be called")


def code(src, thought="step"):
    return f"{thought}\n```python\n{src}\n```"


GOLD = "68.0"


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "temps.csv"
    pd.DataFrame({"temp_c": [10.0, 20.0, 30.0]}).to_csv(path, index=False)
    return {"id": 1, "file_name": "temps.csv", "level": "easy", "concepts": ["Summary Statistics"],
            "csv_path": str(path), "question": "Mean temperature in Fahrenheit?",
            "constraints": "Convert Celsius to Fahrenheit.", "format": "@mean_f[value]",
            "gold": {"mean_f": GOLD}}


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


DIAG_STEP1 = '{"faulty_step": 1, "category": "comprehension", "reason": "Skips the C to F conversion."}'
FIX_STEP1 = code("m = df.temp_c.mean() * 9 / 5 + 32\nprint('mean_f', m)", "Fixed.")


# ---- render_trace ------------------------------------------------------------------------------

def test_render_never_shows_gold_or_scores(task):
    trace = failed_trace(task)
    trace["per_answer"] = {"mean_f": "SENTINEL_PER_ANSWER"}
    trace["predicted"] = {"mean_f": "SENTINEL_PREDICTED"}
    text = render_trace({**task, "gold": {"mean_f": "SENTINEL_GOLD"}}, trace)
    assert GOLD not in text and "SENTINEL" not in text
    for word in ("per_answer", "predicted", "failure_type", "wrong_value"):
        assert word not in text
    assert "Mean temperature in Fahrenheit?" in text and "@mean_f[value]" in text
    assert "=== STEP 1 ===" in text and "df.temp_c.mean()" in text and "20.0" in text
    assert "STOP REASON: answered" in text and "FINAL ANSWER: @mean_f[20.0]" in text
    assert text.endswith("This run's final answer was marked incorrect.")


def test_gold_never_reaches_the_teacher(task):
    trace = failed_trace(task)
    a, b = ScriptedLLM([DIAG_STEP1, FIX_STEP1]), ScriptedLLM([DIAG_STEP1, FIX_STEP1])
    for llm, t in ((a, task), (b, {**task, "gold": {"mean_f": "99.9"}})):
        repair(t, trace, diagnose(t, trace, llm), llm)
    assert a.prompts == b.prompts
    assert all(GOLD not in m["content"] for p in a.prompts for m in p)


def test_render_truncates_and_shrinks_long_traces(task):
    trace = failed_trace(task)
    trace["steps"][0]["output"] = "x" * 5000
    trace["steps"][0]["error"] = "E" * 2000
    text = render_trace(task, trace)
    assert "x" * 800 in text and "x" * 801 not in text and "[truncated 4200 chars]" in text
    assert "E" * 400 in text and "E" * 401 not in text
    small = render_trace(task, trace, max_tokens=500)
    assert "x" * 800 not in small and len(small) < len(text)


def test_render_handles_no_answer_and_no_code_steps(task):
    trace = failed_trace(task)
    trace["steps"].append({"step": 2, "thought": "Let me think.", "code": None, "output": "", "error": None})
    trace.update(final_answer=None, stop_reason="max_steps")
    text = render_trace(task, trace)
    assert "(no code block" in text and "FINAL ANSWER: (none)" in text and "STOP REASON: max_steps" in text


def test_both_prompts_carry_the_trace_and_step_range(task):
    trace = failed_trace(task)
    fwd = diagnosis_messages(task, trace, "forward")[1]["content"]
    bwd = diagnosis_messages(task, trace, "backward")[1]["content"]
    assert "EARLIEST" in fwd and "backwards" in bwd and fwd != bwd
    for p in (fwd, bwd):
        assert "numbered 0 to 1" in p and "df.temp_c.mean()" in p and "benchmark_issue" in p
    with pytest.raises(ValueError):
        diagnosis_messages(task, trace, "sideways")


# ---- parsing -----------------------------------------------------------------------------------

def test_find_json_handles_fences_think_and_junk():
    assert find_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert find_json('<think>{"no": 1}</think>Sure! Here: {"a": {"b": 2}} hope it helps {"c": 3}') == {"a": {"b": 2}}
    assert find_json("set {x} then {\"a\": 1}") == {"a": 1}
    assert find_json("no json here") is None


@pytest.mark.parametrize("reply,step", [
    ('{"faulty_step": 1, "category": "method", "reason": "r"}', 1),
    ('{"faulty_step": "0", "category": "Method", "reason": "r"}', 0),
    ('{"faulty_step": "final", "category": "format", "reason": "r"}', "FINAL"),
    ('{"faulty_step": "NONE", "category": "budget", "reason": "r"}', "NONE"),
])
def test_parse_valid(reply, step):
    d, why = parse_diagnosis(reply, n_steps=2)
    assert why is None and d["faulty_step"] == step


@pytest.mark.parametrize("reply,why", [
    ('{"faulty_step": 2, "category": "method"}', "does not exist"),
    ('{"faulty_step": -1, "category": "method"}', "does not exist"),
    ('{"faulty_step": "step 1", "category": "method"}', "not a step number"),
    ('{"faulty_step": true, "category": "method"}', "not a step number"),
    ('{"faulty_step": 1, "category": "laziness"}', "category"),
    ("I think step 1 is wrong.", "no JSON"),
])
def test_parse_invalid(reply, why):
    d, err = parse_diagnosis(reply, n_steps=2)
    assert d is None and why in err


# ---- diagnose ----------------------------------------------------------------------------------

def test_diagnose_parses_fenced_reply(task):
    llm = ScriptedLLM([f"Here you go:\n```json\n{DIAG_STEP1}\n```"])
    d = diagnose(task, failed_trace(task), llm)
    assert (d["faulty_step"], d["category"]) == (1, "comprehension")
    assert d["llm_calls"] == 1 and d["prompt_tokens"] == 10 and d["completion_tokens"] == 5
    assert d["invalid"] is None and d["context_overflow"] is False and d["prompt"] == "forward"


def test_diagnose_retries_once_with_the_reason(task):
    llm = ScriptedLLM(['{"faulty_step": 7, "category": "method", "reason": "r"}', DIAG_STEP1])
    d = diagnose(task, failed_trace(task), llm, prompt="backward")
    assert d["faulty_step"] == 1 and d["llm_calls"] == 2 and d["prompt_tokens"] == 20
    retry = llm.prompts[1][-1]["content"]
    assert "step 7 does not exist" in retry and llm.prompts[1][-2]["role"] == "assistant"


def test_diagnose_abstains_after_two_bad_replies(task):
    llm = ScriptedLLM(["no idea", '{"faulty_step": 9}'])
    d = diagnose(task, failed_trace(task), llm)
    assert d["faulty_step"] is None and d["category"] is None and d["llm_calls"] == 2
    assert d["raw"] == '{"faulty_step": 9}' and d["invalid"]


def test_context_overflow_flag(task):
    trace = failed_trace(task)
    assert diagnose(task, trace, ScriptedLLM([DIAG_STEP1], prompt_tokens=600, num_ctx=1024))["context_overflow"]
    assert not diagnose(task, trace, ScriptedLLM([DIAG_STEP1], prompt_tokens=500, num_ctx=1024))["context_overflow"]


# ---- repair ------------------------------------------------------------------------------------

def test_extract_code_and_answer():
    assert extract_code("<think>x</think>ok\n```python\nprint(1)\n```\n```python\nprint(2)\n```") == "print(1)\n"
    assert extract_code("print(1)") is None
    assert extract_answer("FINAL ANSWER: @a[1.5], @b[x] done") == "@a[1.5] @b[x]"
    assert extract_answer("The answer is @a[2].") == "@a[2]"
    assert extract_answer("FINAL ANSWER: 1.5") is None


def test_code_repair_prompt_and_output(task):
    trace = failed_trace(task)
    llm = ScriptedLLM([FIX_STEP1])
    fix = repair(task, trace, {"faulty_step": 1, "category": "comprehension", "reason": "No C to F."}, llm)
    assert fix["kind"] == "code" and fix["step"] == 1 and "9 / 5 + 32" in fix["repaired_code"]
    assert replay_kwargs(fix) == {"repaired_code": fix["repaired_code"]}
    assert fix["llm_calls"] == 1 and fix["prompt_tokens"] == 10
    prompt = llm.prompts[0][1]["content"]
    assert "replace step 1" in prompt and "steps 0 to 0" in prompt and "No C to F." in prompt


def test_code_repair_of_step_0_mentions_fresh_session(task):
    llm = ScriptedLLM([FIX_STEP1])
    repair(task, failed_trace(task), {"faulty_step": 0, "category": "data_handling", "reason": "r"}, llm)
    assert "fresh Python session" in llm.prompts[0][1]["content"]


def test_code_repair_localizes_csv_paths(task):
    llm = ScriptedLLM([code("df = pd.read_csv('/content/x/da-dev-tables/temps.csv')")])
    fix = repair(task, failed_trace(task), {"faulty_step": 0, "category": "data_handling", "reason": "r"}, llm)
    assert task["csv_path"] in fix["repaired_code"]


def test_repair_retries_then_abstains(task):
    trace = failed_trace(task)
    d = {"faulty_step": 1, "category": "method", "reason": "r"}
    fix = repair(task, trace, d, ScriptedLLM(["just use 68", FIX_STEP1]))
    assert fix["kind"] == "code" and fix["llm_calls"] == 2
    fix = repair(task, trace, d, ScriptedLLM(["no", "still no"]))
    assert fix["kind"] == "abstain" and fix["llm_calls"] == 2 and replay_kwargs(fix) == {}


@pytest.mark.parametrize("step", [None, "NONE", 5])
def test_repair_abstains_without_a_step(task, step):
    fix = repair(task, failed_trace(task), {"faulty_step": step, "category": "budget"}, NoCalls())
    assert fix["kind"] == "abstain" and fix["llm_calls"] == 0 and fix["prompt_tokens"] == 0


def test_final_repair_needs_no_worker_call(task):
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is 68 F."
    teacher = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    fix = repair(task, trace, {"faulty_step": "FINAL", "category": "format", "reason": "r"}, teacher)
    assert fix == {**fix, "kind": "final_answer", "repaired_answer": "@mean_f[68.0]"}
    assert "@mean_f[value]" in teacher.prompts[0][1]["content"]
    new = replay(task, trace, fix.get("step"), NoCalls(), **replay_kwargs(fix))
    assert new["tokens"] == 0 and score(new["final_answer"], task["gold"])[0] is True


# ---- end to end --------------------------------------------------------------------------------

def test_end_to_end_diagnose_repair_replay(task):
    trace = failed_trace(task)
    teacher = ScriptedLLM([DIAG_STEP1, FIX_STEP1])
    worker = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    d = diagnose(task, trace, teacher)
    fix = repair(task, trace, d, teacher)
    new = replay(task, trace, fix["step"], worker, **replay_kwargs(fix))
    assert new["prefix_mismatches"] == [] and new["steps"][1]["output"].strip() == "mean_f 68.0"
    assert score(new["final_answer"], task["gold"])[0] is True


def three_tasks(task):
    tasks = [{**task, "id": i} for i in (1, 2, 3)]
    traces = {}
    for t in tasks:
        tr = failed_trace(t)
        tr["task_id"] = t["id"]
        traces[t["id"]] = tr
    return tasks, traces


def test_runner_is_model_major_and_summarizes(task, tmp_path):
    tasks, traces = three_tasks(task)
    order = []

    class Logged(ScriptedLLM):
        def chat(self, messages):
            order.append(self.model)
            return super().chat(messages)

    teacher = Logged([DIAG_STEP1,                                                       # task 1: step 1
                      '{"faulty_step": "FINAL", "category": "format", "reason": "r"}',  # task 2: FINAL
                      '{"faulty_step": "NONE", "category": "budget", "reason": "r"}',   # task 3: NONE
                      FIX_STEP1, "FINAL ANSWER: @mean_f[68.0]"])
    teacher.model = "teacher"
    worker = Logged(["FINAL ANSWER: @mean_f[68.0]"])
    worker.model = "worker"
    d_sum, s = run(tasks, traces, teacher, worker, "forward", str(tmp_path),
                   orig_types={1: "wrong_value"}, log=lambda *_: None)
    assert order == ["teacher"] * 5 + ["worker"]
    assert d_sum["faulty_step_kinds"] == {"step": 1, "FINAL": 1, "NONE": 1}
    rows = [json.loads(x) for x in open(tmp_path / "replays.jsonl")]
    assert [r["repair_kind"] for r in rows] == ["code", "final_answer", "abstain"]
    assert [r["recovered"] for r in rows] == [True, True, False]
    r1 = rows[0]
    assert r1["tokens"] == {"diagnosis": 15, "repair": 15, "replay": 15, "total": 45}
    assert r1["llm_calls"]["total"] == 3 and r1["diagnoser_model"] == "teacher" and r1["prompt"] == "forward"
    assert r1["orig_failure_type"] == "wrong_value" and r1["prefix_mismatches"] == []
    assert s["recovered"] == 2 and s["recovered_by_code_repair"] == 1
    assert s["recovered_by_final_answer_repair"] == 1 and s["abstention_rate"] == 0.333
    assert (tmp_path / "replays" / "trace_1.json").exists() and (tmp_path / "summary.json").exists()


def test_runner_resumes_and_diagnose_only(task, tmp_path):
    tasks, traces = three_tasks(task)
    teacher = ScriptedLLM([DIAG_STEP1] * 3)
    d_sum, s = run(tasks[:2], traces, teacher, NoCalls(), "backward", str(tmp_path),
                   diagnose_only=True, log=lambda *_: None)
    assert s is None and d_sum["n_tasks"] == 2 and not (tmp_path / "repairs.jsonl").exists()
    run(tasks, traces, teacher, NoCalls(), "backward", str(tmp_path), diagnose_only=True, log=lambda *_: None)
    rows = [json.loads(x) for x in open(tmp_path / "diagnoses.jsonl")]
    assert [r["task_id"] for r in rows] == [1, 2, 3] and teacher.replies == []
    with pytest.raises(ValueError, match="another --out"):
        run(tasks, traces, ScriptedLLM([]), NoCalls(), "forward", str(tmp_path), log=lambda *_: None)


def test_runner_retries_harness_errors(task, tmp_path):
    tasks, traces = three_tasks(task)

    class Down:
        model = "scripted"

        def chat(self, messages):
            raise ConnectionError("Ollama is not running")
    d_sum, s = run(tasks, traces, Down(), NoCalls(), "forward", str(tmp_path), log=lambda *_: None)
    assert s is None and d_sum["n_tasks"] == 0
    teacher = ScriptedLLM(['{"faulty_step": "NONE", "category": "budget", "reason": "r"}'] * 3)
    d_sum, s = run(tasks, traces, teacher, NoCalls(), "forward", str(tmp_path), log=lambda *_: None)
    assert d_sum["n_tasks"] == 3 and s["abstention_rate"] == 1.0 and s["recovery"] == 0.0


def test_summarize_with_no_rows():
    assert summarize([])["n_tasks"] == 0


# ---- v2: prompt rules, version, no-op guard, FINAL format retry --------------------------------

def test_rules_and_version_are_recorded(task):
    from agentreplay.diagnose import PROMPT_VERSION
    trace = failed_trace(task)
    for p in ("forward", "backward"):
        text = diagnosis_messages(task, trace, p)[1]["content"]
        assert "only the final\n  answer line is malformed, label FINAL" in text
        assert "A data-loading or inspection step is the faulty step only if" in text
    d = diagnose(task, trace, ScriptedLLM([DIAG_STEP1]))
    fix = repair(task, trace, d, ScriptedLLM([FIX_STEP1]))
    assert d["prompt_version"] == fix["prompt_version"] == PROMPT_VERSION == "v3"


def test_repair_prompt_asks_for_a_minimal_grounded_change(task):
    llm = ScriptedLLM([FIX_STEP1])
    repair(task, failed_trace(task), {"faulty_step": 1, "category": "method", "reason": "r"}, llm)
    prompt = llm.prompts[0][1]["content"]
    assert "Fix only step 1" in prompt and "must change the computation" in prompt
    assert "check it and print it at the start" in prompt


NOOP_STEP1 = code("# compute the mean again\nm = df.temp_c.mean()   # same thing\n\nprint('mean is', m)\nprint(df.shape)")


def test_noop_repair_is_retried_with_feedback(task):
    llm = ScriptedLLM([NOOP_STEP1, FIX_STEP1])
    fix = repair(task, failed_trace(task), {"faulty_step": 1, "category": "method", "reason": "r"}, llm)
    assert fix["kind"] == "code" and "9 / 5 + 32" in fix["repaired_code"]
    assert fix["repair_noop"] is True and fix["llm_calls"] == 2
    assert "computes the same thing as the original step 1" in llm.prompts[1][-1]["content"]


def test_second_noop_abstains(task):
    llm = ScriptedLLM([NOOP_STEP1, NOOP_STEP1])
    fix = repair(task, failed_trace(task), {"faulty_step": 1, "category": "method", "reason": "r"}, llm)
    assert fix["kind"] == "abstain" and "no-op" in fix["abstain"] and fix["repair_noop"] is True
    assert replay_kwargs(fix) == {}


def test_no_code_then_noop_abstains(task):
    llm = ScriptedLLM(["no code here", NOOP_STEP1])
    fix = repair(task, failed_trace(task), {"faulty_step": 1, "category": "method", "reason": "r"}, llm)
    assert fix["kind"] == "abstain" and fix["repair_noop"] is True


def test_final_repair_retries_a_badly_formatted_answer(task):
    trace = failed_trace(task)
    d = {"faulty_step": "FINAL", "category": "format", "reason": "r"}
    llm = ScriptedLLM(['FINAL ANSWER: @mean_f["68.0"]', "FINAL ANSWER: @mean_f[68.0]"])
    fix = repair(task, trace, d, llm)
    assert fix["repaired_answer"] == "@mean_f[68.0]" and fix["format_ok"] and fix["llm_calls"] == 2
    assert "quoted value" in llm.prompts[1][-1]["content"]
    # Still bad after the retry: kept, but marked.
    fix = repair(task, trace, d, ScriptedLLM(['FINAL ANSWER: @mean_f["68.0"]'] * 2))
    assert fix["kind"] == "final_answer" and fix["format_ok"] is False
    # With the format check off, a quoted answer is accepted at once (ablation).
    fix = repair(task, trace, d, ScriptedLLM(['FINAL ANSWER: @mean_f["68.0"]']), check_format=False)
    assert fix["format_ok"] and fix["llm_calls"] == 1


# ---- v2 runner: versioned rows, format check before repair and after replay, flags ------------

def logged_llm(name, replies, order):
    class Logged(ScriptedLLM):
        def chat(self, messages):
            order.append(self.model)
            return super().chat(messages)
    llm = Logged(replies)
    llm.model = name
    return llm


def one_task(task):
    trace = failed_trace(task)
    return [task], {task["id"]: trace}


def rows_of(path):
    return [json.loads(x) for x in open(path)]


def test_every_row_records_the_prompt_version(task, tmp_path):
    tasks, traces = one_task(task)
    run(tasks, traces, ScriptedLLM([DIAG_STEP1, FIX_STEP1]), ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"]),
        "forward", str(tmp_path), log=lambda *_: None)
    for name in ("diagnoses", "repairs", "replays", "outcomes"):
        assert {r["prompt_version"] for r in rows_of(tmp_path / f"{name}.jsonl")} == {"v3"}
    assert json.load(open(tmp_path / "summary.json"))["prompt_version"] == "v3"


def test_folder_with_v1_rows_is_refused(task, tmp_path):
    tasks, traces = one_task(task)
    with open(tmp_path / "diagnoses.jsonl", "w") as f:  # a v1 row: no prompt_version field
        f.write(json.dumps({"task_id": 1, "diagnoser_model": "scripted", "prompt": "forward",
                            "harness_error": None}) + "\n")
    with pytest.raises(ValueError, match="prompt_version='v1'"):
        run(tasks, traces, ScriptedLLM([]), NoCalls(), "forward", str(tmp_path), log=lambda *_: None)


def test_default_out_folder_names():
    from scripts.run_repair import default_out
    assert default_out("results/pilot/p1/", "qwen3:14b", "forward", False, True).endswith("p1/qwen3-14b_forward_v3")
    assert default_out("p1", "qwen3:8b", "backward", True, True).endswith("qwen3-8b_backward_v3")
    assert default_out("p1", "qwen3:14b", "forward", False, False).endswith("qwen3-14b_forward_v3_nofmt")


def test_format_only_failure_goes_to_final_repair(task, tmp_path):
    tasks, traces = one_task(task)
    traces[1]["final_answer"] = "The mean is 20.0 F."  # no @mean_f[...]; 20.0 was printed at step 1
    order = []
    teacher = logged_llm("teacher", [DIAG_STEP1, "FINAL ANSWER: @mean_f[68.0]"], order)
    _, s = run(tasks, traces, teacher, logged_llm("worker", [], order), "forward", str(tmp_path),
               log=lambda *_: None)
    assert order == ["teacher", "teacher"]  # no code repair, no worker call
    rep = rows_of(tmp_path / "repairs.jsonl")[0]
    assert rep["route"] == "format_check" and rep["format_problems_before"] == ["@mean_f is missing"]
    assert rep["format_only"] is True
    assert "@mean_f is missing" in teacher.prompts[1][1]["content"]
    o = rows_of(tmp_path / "outcomes.jsonl")[0]
    assert o["faulty_step"] == 1 and o["bucket"] == "final_answer" and o["recovered"]
    assert o["final_source"] == "format_check_before_repair"
    assert s["recovered_by_code_repair"] == 0 and s["recovered_by_final_answer_repair"] == 1
    assert s["final_answer_sources"] == {"format_check_before_repair": {"n": 1, "recovered": 1}}


def test_malformed_answer_with_unprinted_values_follows_the_diagnosis(task, tmp_path):
    """28/760-like: the answer is malformed, but 68.0 was never printed, so this is not a
    format-only failure. The diagnosed step is repaired, and the replayed answer is still checked."""
    tasks, traces = one_task(task)
    traces[1]["final_answer"] = "The mean is 68.0 F."
    order = []
    teacher = logged_llm("teacher", [DIAG_STEP1, FIX_STEP1, "FINAL ANSWER: @mean_f[68.0]"], order)
    worker = logged_llm("worker", ['FINAL ANSWER: @mean_f["68.0"]'], order)
    _, s = run(tasks, traces, teacher, worker, "forward", str(tmp_path), log=lambda *_: None)
    rep = rows_of(tmp_path / "repairs.jsonl")[0]
    assert rep["route"] == "diagnosis" and rep["format_only"] is False
    assert rep["format_problems_before"] == ["@mean_f is missing"] and rep["fix"]["kind"] == "code"
    assert order == ["teacher", "teacher", "worker", "teacher"]  # code repair, replay, format fix
    o = rows_of(tmp_path / "outcomes.jsonl")[0]
    assert o["recovered"] and o["final_source"] == "format_check_after_replay" and o["bucket"] == "final_answer"


def test_final_repair_prompt_asks_for_values_as_printed(task):
    llm = ScriptedLLM(["FINAL ANSWER: @mean_f[20.0]"])
    repair(task, failed_trace(task), {"faulty_step": "FINAL", "category": "format", "reason": "r"}, llm)
    prompt = llm.prompts[0][1]["content"]
    assert "exactly as it was printed, with the same spacing and punctuation" in prompt
    assert "Never wrap a value in quotation marks" in prompt and "separated by a comma and a space" in prompt


def test_malformed_replayed_answer_gets_one_format_fix(task, tmp_path):
    tasks, traces = one_task(task)
    order = []
    teacher = logged_llm("teacher", [DIAG_STEP1, FIX_STEP1, "FINAL ANSWER: @mean_f[68.0]"], order)
    worker = logged_llm("worker", ['FINAL ANSWER: @mean_f["68.0"]'], order)
    _, s = run(tasks, traces, teacher, worker, "forward", str(tmp_path), log=lambda *_: None)
    assert order == ["teacher", "teacher", "worker", "teacher"]  # still model-major
    rep = rows_of(tmp_path / "replays.jsonl")[0]
    assert rep["repair_kind"] == "code" and not rep["recovered"] and "quoted" in rep["format_problems_after"][0]
    o = rows_of(tmp_path / "outcomes.jsonl")[0]
    assert o["recovered"] and o["bucket"] == "final_answer" and o["final_source"] == "format_check_after_replay"
    assert o["tokens"] == {"diagnosis": 15, "repair": 15, "replay": 15, "format_fix": 15, "total": 60}
    assert o["llm_calls"]["total"] == 4
    assert s["recovered_by_code_repair"] == 0 and s["recovered_by_final_answer_repair"] == 1
    assert (tmp_path / "replays" / "trace_1_format.json").exists()


def test_format_check_off_is_a_clean_ablation(task, tmp_path):
    tasks, traces = one_task(task)
    traces[1]["final_answer"] = "The mean is 20.0 F."
    order = []
    teacher = logged_llm("teacher", [DIAG_STEP1, FIX_STEP1], order)
    worker = logged_llm("worker", ['FINAL ANSWER: @mean_f["68.0"]'], order)
    _, s = run(tasks, traces, teacher, worker, "forward", str(tmp_path), log=lambda *_: None,
               format_check=False)
    assert order == ["teacher", "teacher", "worker"]  # diagnosis followed; no format fix
    assert rows_of(tmp_path / "repairs.jsonl")[0]["route"] == "diagnosis"
    assert not (tmp_path / "format_fixes.jsonl").exists()
    assert s["recovered"] == 0 and s["format_check"] is False and s["repair_kinds"] == {"code": 1}


def test_noop_and_whole_task_are_counted(task, tmp_path):
    tasks, traces = one_task(task)
    teacher = ScriptedLLM([DIAG_STEP1, NOOP_STEP1, FIX_STEP1])
    _, s = run(tasks, traces, teacher, ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"]), "forward",
               str(tmp_path), log=lambda *_: None)
    o = rows_of(tmp_path / "outcomes.jsonl")[0]
    # FIX_STEP1 prints the answer value and the worker answers with no more code.
    assert o["repair_noop"] and o["whole_task"] and o["recovered"] and o["bucket"] == "code"
    assert s["repair_noops"] == 1 and s["whole_task_repairs"] == 1 and s["whole_task_task_ids"] == [1]
    tasks, traces = one_task(task)
    _, s = run(tasks, traces, ScriptedLLM([DIAG_STEP1, NOOP_STEP1, NOOP_STEP1]), NoCalls(), "forward",
               str(tmp_path / "b"), log=lambda *_: None)
    assert s["noop_abstentions"] == 1 and s["abstention_rate"] == 1.0


# ---- format_fix: the format check on any answer (e.g. baseline outputs) ---------------------------

from agentreplay.diagnose import format_fix  # noqa: E402


def test_format_fix_routes_without_a_model(task):
    trace = failed_trace(task)  # step 1 printed 20.0
    d = format_fix(task, trace, "The mean is 20.0")
    assert d["route"] == "format_check" and d["reason"] == "format_only"
    assert d["repaired_answer"] is None and d["fix"] is None
    assert format_fix(task, trace, "The mean is 68.0", NoCalls())["reason"] == "not_format_only"
    assert format_fix(task, trace, "@mean_f[20.0]", NoCalls())["reason"] == "well_formed"
    assert format_fix(task, trace, None, NoCalls())["reason"] == "no_answer"


def test_format_fix_repairs_the_given_answer_and_replays(task):
    trace = failed_trace(task)
    llm = ScriptedLLM(['FINAL ANSWER: @mean_f["20.0"]', "FINAL ANSWER: @mean_f[20.0]"])
    d = format_fix(task, trace, "mean_f = 20.0", llm)
    assert d["repaired_answer"] == "@mean_f[20.0]" and d["format_ok"] is True
    assert d["fix"]["kind"] == "final_answer" and d["fix"]["llm_calls"] == 2  # quoted, retried once
    prompt = llm.prompts[0][1]["content"]
    assert "FINAL ANSWER: mean_f = 20.0" in prompt and "@mean_f is missing" in prompt  # the given answer
    assert trace["final_answer"] == "@mean_f[20.0]"  # the trace itself is not changed
    new = replay(task, trace, None, repaired_answer=d["repaired_answer"])
    assert new["final_answer"] == "@mean_f[20.0]" and not score(new["final_answer"], task["gold"])[0]
