"""Tests for the labeling tools. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import pytest

from scripts.agreement import agreement, read_labels
from scripts.show_trace import render

HEADER = "task_id,labeler,faulty_step,category,confidence,ambiguous_reason,notes,minutes\n"


def sheet(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(HEADER + "".join(f"{r},x,,\n" for r in rows))
    return str(path)


def test_agreement_counts_and_disagreements(tmp_path):
    a = read_labels(sheet(tmp_path, "a.csv", ["1,KC,2,method,sure", "2,KC,FINAL,format,sure",
                                              "3,KC,0,comprehension,unsure", "4,KC,1,code_error,sure"]))
    b = read_labels(sheet(tmp_path, "b.csv", ["1,SR,2,method,sure", "2,SR,final,format,sure",
                                              "3,SR,1,comprehension,sure", "5,SR,NONE,budget,sure"]))
    res = agreement(a, b)
    assert res["n_common"] == 3 and res["only_first"] == [4] and res["only_second"] == [5]
    assert res["faulty_step"]["exact"] == round(2 / 3, 3)
    assert res["category"] == {"exact": 1.0, "kappa": 1.0}
    assert res["disagreements"] == [{"task_id": 3, "faulty_step_1": "0", "faulty_step_2": "1",
                                     "category_1": "comprehension", "category_2": "comprehension"}]


@pytest.mark.parametrize("row, msg", [
    ("1,KC,two,method,sure", "step number"),
    ("1,KC,2,typo,sure", "unknown category"),
    ("1,KC,FINAL,method,sure", "FINAL"),
    ("1,KC,NONE,method,sure", "NONE"),
    ("1,KC,3,format,sure", "FINAL"),
    ("1,KC,3,budget,sure", "NONE"),
])
def test_bad_rows_are_rejected(tmp_path, row, msg):
    with pytest.raises(ValueError, match=msg):
        read_labels(sheet(tmp_path, "a.csv", [row]))


def test_duplicate_task_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        read_labels(sheet(tmp_path, "a.csv", ["1,KC,2,method,sure", "1,KC,3,method,sure"]))


def test_render_shows_task_gold_and_steps():
    trace = {"task_id": 7, "level": "easy", "model": "qwen3:8b", "stop_reason": "answered",
             "failure_type": "wrong_value", "final_answer": "@m[1]",
             "steps": [{"step": 0, "thought": "load", "code": "print(1)\n", "output": "1\n", "error": None},
                       {"step": 1, "thought": "hmm", "code": None, "output": "", "error": None}]}
    task = {"question": "Q?", "constraints": "C", "format": "@m[v]", "gold": {"m": "2"}, "csv_path": "/x.csv"}
    text = render(trace, task)
    for part in ("Q?", "{'m': '2'}", "=== step 0", "print(1)", "=== step 1", "nudged", "FINAL ANSWER: @m[1]"):
        assert part in text
