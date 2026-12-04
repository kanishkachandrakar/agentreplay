"""Tests for the LangGraph repair loop (agentreplay/graph.py). No GPU, model or dataset needed.

voting.vote is Shreya's (still a stub), so every test passes fake_vote, a plain 2-of-3 vote.
Run from the repo root:  python -m pytest tests -q
"""
import re

import pytest

from agentreplay import graph as g
from agentreplay.agent import run_agent
from agentreplay.diagnose import NEUTRAL_LINE, ORACLE_LINE
from tests.test_diagnose import GOLD, NoCalls, ScriptedLLM, code, failed_trace, task  # noqa: F401  (fixture)

DIAG = '{{"faulty_step": {step}, "category": "{cat}", "reason": "r"}}'
DIAG_STEP1 = DIAG.format(step=1, cat="comprehension")
DIAG_NONE = DIAG.format(step='"NONE"', cat="correct")
FIX_RIGHT = code("m = df.temp_c.mean() * 9 / 5 + 32\nprint('mean_f', m)", "Fixed.")
FIX_WRONG = code("m = df.temp_c.median() + 1\nprint('m', m)", "Fixed.")


def fake_vote(diagnoses):
    """2 of 3 agree on faulty_step; NONE, None and invalid are abstain votes."""
    votes = [d.get("faulty_step") if d and d.get("faulty_step") not in (None, "NONE") else None for d in diagnoses]
    for v in votes:
        if v is not None and votes.count(v) >= 2:
            return {"decision": v, "votes": votes, "n_agree": votes.count(v)}
    return {"decision": None, "votes": votes, "n_agree": 0}


class Same:
    """A diagnoser that always gives the same reply and records its prompts."""
    model = "same"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        return self.reply, {"prompt_tokens": 10, "completion_tokens": 5}


class Worker:
    """The frozen worker: answers with the last number its last step printed."""
    model = "qwen3:8b"

    def __init__(self, brackets=True):
        self.brackets, self.prompts = brackets, []

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        nums = re.findall(r"-?\d+\.\d+", messages[-1]["content"])
        v = nums[-1] if nums else "0"
        answer = f"@mean_f[{v}]" if self.brackets else f"@mean_f {v}"
        return f"FINAL ANSWER: {answer}", {"prompt_tokens": 7, "completion_tokens": 3}


def models(teachers, diag_reply=DIAG_STEP1, worker=None, vote=fake_vote):
    diagnosers = [(Same(diag_reply), "forward"), (Same(diag_reply), "backward"), (Same(diag_reply), "forward")]
    return g.Models(diagnosers=diagnosers, teacher=lambda n: teachers.get(n, NoCalls()),
                    worker=worker or Worker(), vote=vote)


def correct_trace(task):
    llm = ScriptedLLM([
        code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})\nprint(df.shape)"),
        code("m = df.temp_c.mean() * 9 / 5 + 32\nprint(m)"),
        f"FINAL ANSWER: @mean_f[{GOLD}]",
    ])
    trace = run_agent(task, llm)
    trace.update({"model": "qwen3:8b", "correct": True})
    return trace


def all_prompts(m):
    llms = [llm for llm, _ in m.diagnosers] + [m.worker]
    return [x["content"] for llm in llms for p in llm.prompts for x in p]


# ---- oracle mode -------------------------------------------------------------------------------

def test_abstain_ends_without_repair(task):
    m = models({}, vote=lambda ds: {"decision": None, "votes": [None] * 3, "n_agree": 0})
    s = g.run_task(task, failed_trace(task), m, "oracle", attempt_cap=3)
    assert s["status"] == "abstained" and s["attempts"] == [] and s["attempt"] == 0
    assert g.outcome(s)["recovered"] is False and g.final_answer(s) == "@mean_f[20.0]"
    assert m.worker.prompts == []


def test_recover_on_attempt_1(task):
    t1 = ScriptedLLM([FIX_RIGHT])
    m = models({1: t1})
    s = g.run_task(task, failed_trace(task), m, "oracle", attempt_cap=3)
    assert s["status"] == "recovered" and len(s["attempts"]) == 1
    a = s["attempts"][0]
    assert (a["route"], a["bucket"], a["correct"], a["final_answer"]) == ("diagnosis", "code", True, f"@mean_f[{GOLD}]")
    assert s["target"] == {"faulty_step": 1, "category": "comprehension", "reason": "r"}
    o = g.outcome(s)
    assert o["recovered"] and o["recovered_at_attempt"] == 1 and o["faulty_steps"] == [1, 1, 1]
    assert ORACLE_LINE in t1.prompts[0][1]["content"]


def test_recover_on_attempt_2_with_note_on_attempt_1(task):
    t1, t2 = ScriptedLLM([FIX_WRONG]), ScriptedLLM([FIX_RIGHT])
    s = g.run_task(task, failed_trace(task), models({1: t1, 2: t2}), "oracle", attempt_cap=3)
    assert s["status"] == "recovered" and [a["correct"] for a in s["attempts"]] == [False, True]
    assert g.outcome(s)["recovered_at_attempt"] == 2
    prompt = t2.prompts[0][1]["content"]
    assert "Write new code to replace step 1" in prompt  # the same voted step
    assert "marked incorrect" in prompt and "df.temp_c.median() + 1" in prompt and "@mean_f[21.0]" in prompt
    assert s["attempts"][1]["note"] in prompt


def test_cap_reached_with_a_format_fix_in_every_attempt(task):
    # Each attempt: a wrong code repair, a malformed replayed answer, one format fix, still wrong.
    # That is the longest path (6 nodes per attempt), so it also checks recursion_limit.
    fmt_fix = "FINAL ANSWER: @mean_f[21.0]"
    teachers = {n: ScriptedLLM([FIX_WRONG, fmt_fix]) for n in (1, 2, 3)}
    s = g.run_task(task, failed_trace(task), models(teachers, worker=Worker(brackets=False)), "oracle", attempt_cap=3)
    assert s["status"] == "cap_reached" and len(s["attempts"]) == 3
    for a in s["attempts"]:
        assert a["format_problems_after"] and a["format_fix"]["kind"] == "final_answer"
        assert a["bucket"] == "final_answer" and a["correct"] is False
    assert g.outcome(s)["recovered"] is False


def test_cap_1_stops_after_one_attempt(task):
    s = g.run_task(task, failed_trace(task), models({1: ScriptedLLM([FIX_WRONG])}), "oracle", attempt_cap=1)
    assert s["status"] == "cap_reached" and len(s["attempts"]) == 1


def test_format_fix_recovers_within_attempt_1(task):
    t1 = ScriptedLLM([FIX_RIGHT, f"FINAL ANSWER: @mean_f[{GOLD}]"])
    s = g.run_task(task, failed_trace(task), models({1: t1}, worker=Worker(brackets=False)), "oracle", attempt_cap=3)
    assert s["status"] == "recovered" and len(s["attempts"]) == 1
    assert s["attempts"][0]["bucket"] == "final_answer"


def test_oracle_format_only_failure_is_repaired_even_if_the_vote_abstains(task):
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is @mean_f 20.0"  # malformed, and 20.0 was printed
    t1 = ScriptedLLM(["FINAL ANSWER: @mean_f[20.0]"])
    s = g.run_task(task, trace, models({1: t1}, diag_reply=DIAG.format(step='"NONE"', cat="budget")),
                   "oracle", attempt_cap=1)
    assert s["vote"]["decision"] is None and s["attempts"][0]["route"] == "format_check"
    assert s["status"] == "cap_reached" and s["attempts"][0]["bucket"] == "final_answer"


def test_no_format_check_skips_the_format_route_and_the_format_fix(task):
    # Format-only failure with an abstaining vote: with the check on it is repaired (test above);
    # with it off the loop abstains.
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is @mean_f 20.0"
    m = models({}, diag_reply=DIAG.format(step='"NONE"', cat="budget"))
    s = g.run_task(task, trace, m, "oracle", attempt_cap=1, format_check=False)
    assert s["status"] == "abstained" and s["route"]["reason"] == "format_check_off"
    # A code repair whose replayed answer is malformed gets no format fix with the check off.
    t1 = ScriptedLLM([FIX_RIGHT])  # a second (format fix) call would raise
    s = g.run_task(task, failed_trace(task), models({1: t1}, worker=Worker(brackets=False)), "oracle",
                   attempt_cap=1, format_check=False)
    a = s["attempts"][0]
    assert a["format_problems_after"] and "format_fix" not in a and a["bucket"] == "code"
    assert len(t1.prompts) == 1 and s["status"] == "cap_reached"


def test_no_format_check_is_oracle_only(task):
    with pytest.raises(ValueError):
        g.initial_state(task, failed_trace(task), "harm", 1, 3, format_check=False)


def test_states_saved_before_the_flag_keep_the_format_check(task):
    state = g.initial_state(task, failed_trace(task), "oracle", 1, 3)
    del state["format_check"]
    assert g._format_check_on(state) is True


def test_attempt_2_is_sampled_and_attempt_1_is_not():
    a1, a2, a3 = (g.teacher_llm("qwen3:14b", n).options for n in (1, 2, 3))
    assert a1 == {"temperature": 0.0, "num_ctx": 16384, "seed": 0}
    assert a2["temperature"] == 0.7 and a2["seed"] == 2 and a3["seed"] == 3 and a2["num_ctx"] == 16384


def test_gold_is_never_shown_to_a_model(task):
    task = {**task, "gold": {"mean_f": "SENTINEL_GOLD"}}
    teachers = {n: ScriptedLLM([FIX_RIGHT]) for n in (1, 2, 3)}
    m = models(teachers)
    s = g.run_task(task, failed_trace(task), m, "oracle", attempt_cap=3)
    assert s["status"] == "cap_reached"
    texts = all_prompts(m) + [x["content"] for t in teachers.values() for p in t.prompts for x in p]
    assert texts and not any("SENTINEL_GOLD" in t for t in texts)


def test_oracle_mode_refuses_a_correct_trace(task):
    with pytest.raises(ValueError):
        g.run_task(task, correct_trace(task), models({}), "oracle")


# ---- harm mode ---------------------------------------------------------------------------------

def test_harm_none_means_no_repair(task):
    m = models({}, diag_reply=DIAG_NONE)
    s = g.run_task(task, correct_trace(task), m, "harm", attempt_cap=3)
    assert s["status"] == "abstained" and s["attempts"] == [] and m.worker.prompts == []
    assert [d["faulty_step"] for d in s["diagnoses"]] == ["NONE"] * 3
    assert g.harm_effect(task, s) == {"correct_before": True, "correct_after": True, "effect": "unchanged"}
    prompt = m.diagnosers[0][0].prompts[0][1]["content"]
    assert NEUTRAL_LINE in prompt and "marked incorrect" not in prompt and "failed" not in prompt


def test_harm_break_right_to_wrong(task):
    t1 = ScriptedLLM([FIX_WRONG])
    s = g.run_task(task, correct_trace(task), models({1: t1}), "harm", attempt_cap=3)
    # The answer is well formed, so the loop stops: the scorer is not used inside harm mode.
    assert s["status"] == "answered" and len(s["attempts"]) == 1 and "correct" not in s["attempts"][0]
    assert g.harm_effect(task, s) == {"correct_before": True, "correct_after": False, "effect": "broken"}
    assert "recovered" not in g.outcome(s)
    assert "failed" not in t1.prompts[0][1]["content"] and NEUTRAL_LINE in t1.prompts[0][1]["content"]


def test_harm_fix_wrong_to_right(task):
    s = g.run_task(task, failed_trace(task), models({1: ScriptedLLM([FIX_RIGHT])}), "harm", attempt_cap=1)
    assert s["status"] == "answered" and g.harm_effect(task, s)["effect"] == "fixed"


def test_harm_retries_only_a_malformed_answer(task):
    t1 = ScriptedLLM([FIX_WRONG, "no answer here", "still none"])  # the format fix abstains
    t2 = ScriptedLLM([FIX_RIGHT, "FINAL ANSWER: @mean_f[68.0]"])
    s = g.run_task(task, failed_trace(task), models({1: t1, 2: t2}, worker=Worker(brackets=False)), "harm",
                   attempt_cap=3)
    assert s["status"] == "answered" and len(s["attempts"]) == 2
    note = t2.prompts[0][1]["content"]
    assert "does not follow the required format" in note and "marked incorrect" not in note
