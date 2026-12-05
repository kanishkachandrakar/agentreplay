"""RQ2 / RQ3 tables (scripts/rq.py) on made-up outcomes. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import csv
import json

import pandas as pd
import pytest

from scripts import analyze, rq

COLS = ["task_id", "labeler", "faulty_step", "category", "confidence", "ambiguous_reason", "notes", "minutes"]
LABELS = {1: ("1", "data_handling"), 2: ("FINAL", "format"), 3: ("NONE", "benchmark_issue"), 4: ("0", "method")}
# faulty_steps: 14B forward, 14B backward, 8B forward
OUTCOMES = [
    {"task_id": 1, "faulty_steps": [1, 1, 2], "decision": 1, "recovered": True},
    {"task_id": 2, "faulty_steps": ["FINAL", 0, "FINAL"], "decision": "FINAL", "recovered": True},
    {"task_id": 3, "faulty_steps": ["NONE", 2, None], "decision": None, "recovered": False},
    {"task_id": 4, "faulty_steps": [1, "NONE", 0], "decision": None, "recovered": False},
]


def outcome_row(r):
    return {**r, "tokens": {"total": 100}, "seconds": {"total": 10.0}, "llm_calls": {"total": 5}, "tool_calls": 2,
            "n_attempts": 1}


def labels():
    return {t: {"faulty_step": s, "category": c} for t, (s, c) in LABELS.items()}


@pytest.fixture
def root(tmp_path):
    run = tmp_path / "results" / "graph" / "heldout_oracle_cap1"
    run.mkdir(parents=True)
    (run / "outcomes.jsonl").write_text("".join(json.dumps(outcome_row(r)) + "\n" for r in OUTCOMES))
    with open(tmp_path / "final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, restval="")
        w.writeheader()
        w.writerows({"task_id": t, "labeler": "final", "faulty_step": s, "category": c, "notes": "fix: x"}
                    for t, (s, c) in LABELS.items())
    return tmp_path


def test_rq2_accuracy_abstention_and_benchmark_exclusion():
    t = rq.rq2(labels(), OUTCOMES).set_index("predictor")
    assert list(t.index) == ["14B forward", "14B backward", "8B forward", "vote (2 of 3)"]
    # 14B forward: right on 1, 2, 3 (NONE matches NONE); wrong on 4
    assert (t.loc["14B forward", "correct"], t.loc["14B forward", "abstained"]) == (3, 1)
    assert t.loc["14B forward", "correct_excl_benchmark"] == 2 and t.loc["14B forward", "n_excl_benchmark"] == 3
    # 14B backward: right on 1 only; abstains (NONE) on 4
    assert (t.loc["14B backward", "correct"], t.loc["14B backward", "abstained"]) == (1, 1)
    # 8B forward: right on 2 and 4; None on 3 is an abstention
    assert (t.loc["8B forward", "correct"], t.loc["8B forward", "abstained"]) == (2, 1)
    # vote: right on 1 and 2; abstains on 3 and 4 (and never matches a NONE label)
    assert (t.loc["vote (2 of 3)", "correct"], t.loc["vote (2 of 3)", "abstention_rate"]) == (2, 0.5)
    assert t.loc["vote (2 of 3)", "accuracy_excl_benchmark"] == round(2 / 3, 3)


def test_cis_come_from_analyze_bootstrap(monkeypatch):
    def todo(values):
        raise NotImplementedError

    monkeypatch.setattr(analyze, "bootstrap_ci", todo)
    assert rq.ci([1, 0]) == (None, None)  # empty while it is a TODO
    monkeypatch.setattr(analyze, "bootstrap_ci", lambda v: (sum(v) / len(v), 0.1, 0.9))
    t = rq.rq2(labels(), OUTCOMES)
    assert (t.ci_low == 0.1).all() and (t.ci_high_excl_benchmark == 0.9).all()


def test_rq3_by_category_with_all_row():
    per_task = pd.DataFrame([{"method": "agentreplay_cap1", "task_id": r["task_id"], "recovered": r["recovered"]}
                             for r in OUTCOMES] +
                            [{"method": "restart+fmt@1", "task_id": t, "recovered": t == 3} for t in LABELS] +
                            [{"method": "oracle_step", "task_id": t, "recovered": True} for t in LABELS])
    t = rq.rq3(labels(), per_task)
    assert list(dict.fromkeys(t.method)) == ["agentreplay_cap1", "oracle_step", "restart+fmt@1"]
    ours = t[t.method == "agentreplay_cap1"].set_index("category")
    assert list(ours.index) == ["data_handling", "method", "format", "benchmark_issue", "all"]
    assert ours.loc["format", "recovered"] == 1 and ours.loc["all", "recovery"] == 0.5


def test_main_writes_both_tables(root, capsys):
    rq.main(["--labels", str(root / "final.csv"), "--root", str(root / "results")])
    t2 = pd.read_csv(root / "results" / "tables" / "rq2.csv")
    t3 = pd.read_csv(root / "results" / "tables" / "rq3.csv")
    assert len(t2) == 4 and set(t3.method) == {"agentreplay_cap1"}
    assert t2.ci_low.notna().all() and t3.ci_low.notna().all()  # bootstrap_ci is implemented
    assert "bootstrap_ci is implemented" not in capsys.readouterr().out


def test_main_refuses_an_unfinished_label_file(root):
    with open(root / "final.csv", "a") as f:
        f.write("5,,,,,,,\n")
    with pytest.raises(SystemExit, match="no faulty_step"):
        rq.main(["--labels", str(root / "final.csv"), "--root", str(root / "results")])


def test_main_refuses_labels_for_other_tasks(root):
    with open(root / "final.csv", "a") as f:
        f.write("5,final,2,method,sure,,,\n")
    with pytest.raises(SystemExit, match="different tasks"):
        rq.main(["--labels", str(root / "final.csv"), "--root", str(root / "results")])
