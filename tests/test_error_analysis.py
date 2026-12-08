"""scripts/error_analysis.py: the report's error-analysis numbers.

Run from the repo root:  python -m pytest tests -q
"""
import os

import pandas as pd
import pytest

from scripts import error_analysis as ea

LABELS = {1: {"faulty_step": "2", "category": "data_handling"},
          2: {"faulty_step": "0", "category": "code_error"},
          3: {"faulty_step": "FINAL", "category": "format"},
          4: {"faulty_step": "1", "category": "data_handling"}}
OUTCOMES = [{"task_id": 1, "decision": 2, "recovered": False},
            {"task_id": 2, "decision": 0, "recovered": True},
            {"task_id": 3, "decision": None, "recovered": True},
            {"task_id": 4, "decision": "FINAL", "recovered": False}]


def test_vote_key():
    assert ea.vote_key(2, "2") == "names the labeled step"
    assert ea.vote_key("FINAL", "FINAL") == "names the labeled step"
    assert ea.vote_key(1, "2") == "names another step"
    assert ea.vote_key(None, "NONE") == "abstains"


def test_vote_table():
    t = ea.vote_table(LABELS, OUTCOMES).set_index(["subset", "vote"])
    assert list(t.columns) == ["runs", "recovered"]
    assert tuple(t.loc[("all", "names the labeled step")]) == (2, 1)
    assert tuple(t.loc[("all", "names another step")]) == (1, 0)
    assert tuple(t.loc[("all", "abstains")]) == (1, 1)
    assert tuple(t.loc[("data_handling", "names the labeled step")]) == (1, 0)
    assert tuple(t.loc[("data_handling", "names another step")]) == (1, 0)
    assert t.loc["all"].runs.sum() == len(OUTCOMES)


def test_tokens_per_recovery():
    per_task = pd.DataFrame([{"method": m, "task_id": i, "recovered": rec, "tokens": tok, "seconds": 1.0,
                              "llm_calls": 1, "tool_calls": 1, "attempts": 1}
                             for m, rec, tok in (("agentreplay_cap1", True, 100), ("restart@1", False, 50))
                             for i in (1, 2)])
    per_task.loc[1, "recovered"] = False  # agentreplay: 1 of 2 recovered
    t = ea.tokens_per_recovery(per_task).set_index("method")
    assert t.loc["agentreplay_cap1", "tokens_per_recovery"] == 200  # 100 tokens x 2 tasks / 1 recovery
    assert pd.isna(t.loc["restart@1", "tokens_per_recovery"])


def test_combined():
    per_task = pd.DataFrame([{"method": "agentreplay_cap1", "task_id": t, "recovered": t in (1, 2)} for t in (1, 2, 3, 4)])
    teacher = [{"task_id": 2, "attempt": 1, "correct": True}, {"task_id": 3, "attempt": 1, "correct": False},
               {"task_id": 3, "attempt": 2, "correct": True}, {"task_id": 4, "attempt": 1, "correct": True}]
    assert ea.combined(per_task, teacher) == (3, 3)  # {1, 2} | {2, 4}; within 2 = {2, 3, 4}


@pytest.mark.skipif(not os.path.exists("labels/final.csv")
                    or not os.path.exists("results/baselines/qwen3-8b_heldout/teacher_restart.jsonl"),
                    reason="needs labels/final.csv and the held-out baseline rows")
def test_committed_heldout_numbers():
    """The numbers in the report's Analysis section come out of the committed results."""
    from scripts import analyze
    from scripts.run_oracle_step import read_label_file
    labels = {t: {"faulty_step": r["faulty_step"], "category": r["category"]}
              for t, r in read_label_file("labels/final.csv").items()}
    outcomes = analyze._read_jsonl("results/graph/heldout_oracle_cap1/outcomes.jsonl")
    t = ea.vote_table(labels, outcomes).set_index(["subset", "vote"])
    assert tuple(t.loc[("all", "names the labeled step")]) == (19, 7)
    assert tuple(t.loc[("all", "names another step")]) == (15, 3)
    assert tuple(t.loc[("all", "abstains")]) == (16, 1)
    assert tuple(t.loc[("data_handling", "names the labeled step")]) == (11, 1)
    per_task = analyze.load_all("heldout")
    tok = ea.tokens_per_recovery(per_task).set_index("method").tokens_per_recovery
    assert (round(tok["agentreplay_cap1"], -2), round(tok["teacher_restart+fmt@1"], -2)) == (42500, 17200)
    rows = analyze._attempt_rows("results/baselines/qwen3-8b_heldout", "teacher_restart", True)
    assert ea.combined(per_task, rows) == (21, 22)
