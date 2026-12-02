"""Tests for the worker loop and replay. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import pandas as pd
import pytest

from agentreplay.agent import run_agent
from agentreplay.replay import replay
from agentreplay.scoring import score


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


def failed_run(task):
    """A run whose step 1 forgets the unit conversion, so the answer is wrong."""
    llm = ScriptedLLM([
        code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})\nprint(df.shape)"),
        code("m = df.temp_c.mean()\nprint(m)"),
        "FINAL ANSWER: @mean_f[20.0]",
    ])
    return run_agent(task, llm)


def test_original_run_fails(task):
    trace = failed_run(task)
    assert len(trace["steps"]) == 2 and trace["stop_reason"] == "answered"
    assert score(trace["final_answer"], task["gold"])[0] is False


def test_code_repair_replays_prefix_and_recovers(task):
    trace = failed_run(task)
    llm = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    new = replay(task, trace, k=1, llm=llm, repaired_code="m = df.temp_c.mean() * 9 / 5 + 32\nprint(m)")

    # Step 0 was re-run in a fresh executor, so `df` existed for the repaired step.
    assert new["steps"][0]["rerun"] and new["prefix_mismatches"] == []
    assert new["steps"][1]["repaired"] and new["steps"][1]["error"] is None
    assert new["steps"][1]["output"].strip() == "68.0"
    assert score(new["final_answer"], task["gold"])[0] is True
    # The worker saw the repaired step and its output, not the faulty one.
    last_prompt = llm.prompts[-1]
    assert "9 / 5 + 32" in last_prompt[-2]["content"] and "68.0" in last_prompt[-1]["content"]
    assert all("df.temp_c.mean()\nprint" not in m["content"] for m in last_prompt)
    # Only new LLM calls are counted.
    assert new["tokens"] == 15
    assert new["repair"]["original_code"].startswith("m = df.temp_c.mean()")


def test_replay_does_not_modify_original(task):
    trace = failed_run(task)
    before = repr(trace)
    replay(task, trace, k=1, llm=ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"]),
           repaired_code="m = df.temp_c.mean() * 9 / 5 + 32\nprint(m)")
    assert repr(trace) == before


def test_final_answer_repair_needs_no_llm(task):
    trace = failed_run(task)
    new = replay(task, trace, k=None, repaired_answer="@mean_f[68.0]")
    assert new["repair"]["kind"] == "final_answer" and new["tokens"] == 0
    assert score(new["final_answer"], task["gold"])[0] is True


def test_late_repair_still_gets_steps(task):
    """A repair at the last allowed step keeps at least min_steps_after more steps."""
    llm = ScriptedLLM([code(f"import pandas as pd\ndf = pd.read_csv({task['csv_path']!r})")]
                      + [code("print(df.nonexistent)")] * 7)
    trace = run_agent(task, llm, max_steps=8)
    assert trace["stop_reason"] == "max_steps"
    fix = ScriptedLLM(["FINAL ANSWER: @mean_f[68.0]"])
    new = replay(task, trace, k=7, llm=fix, repaired_code="print(df.temp_c.mean() * 9 / 5 + 32)")
    assert new["stop_reason"] == "answered"


def test_bad_arguments(task):
    trace = failed_run(task)
    with pytest.raises(ValueError):
        replay(task, trace, k=1)
    with pytest.raises(ValueError):
        replay(task, trace, k=5, llm=ScriptedLLM([]), repaired_code="print(1)")


def test_on_step_sees_every_replayed_step_in_order(task):
    trace = failed_run(task)
    seen = []
    llm = ScriptedLLM([code("print(round(m, 1))"), "FINAL ANSWER: @mean_f[68.0]"])
    new = replay(task, trace, k=1, llm=llm, repaired_code="m = df.temp_c.mean() * 9 / 5 + 32\nprint(m)",
                 on_step=lambda s: seen.append(dict(s)))
    assert seen == new["steps"]  # the re-run step 0, the repaired step 1, then the worker's step 2
    assert [s["step"] for s in seen] == [0, 1, 2] and seen[0]["rerun"] and seen[1]["repaired"]
    without = replay(task, trace, k=1, llm=ScriptedLLM([code("print(round(m, 1))"), "FINAL ANSWER: @mean_f[68.0]"]),
                     repaired_code="m = df.temp_c.mean() * 9 / 5 + 32\nprint(m)")
    assert without["steps"] == new["steps"] and without["final_answer"] == new["final_answer"]
