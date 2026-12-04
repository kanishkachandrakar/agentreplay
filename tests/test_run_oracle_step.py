"""The oracle-step ablation (scripts/run_oracle_step.py). No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import csv
import json

import pytest

from scripts import run_oracle_step as ros
from tests.test_diagnose import NoCalls, failed_trace, task  # noqa: F401  (fixture)
from tests.test_graph import FIX_RIGHT, Worker

SECRET_NOTE = "SECRET-NOTE use temp_c * 9 / 5 + 32"
SECRET_AMBIG = "SECRET-AMBIGUOUS step 0 or step 1"
COLS = ["task_id", "labeler", "faulty_step", "category", "confidence", "ambiguous_reason", "notes", "minutes"]


class Teacher:
    """Records every prompt; a code repair for a step, an answer line for FINAL."""
    model = "fake-teacher"

    def __init__(self):
        self.prompts = []

    def chat(self, messages):
        self.prompts.append([dict(m) for m in messages])
        text = messages[1]["content"]
        reply = FIX_RIGHT if "replace step" in text else "FINAL ANSWER: @mean_f[20.0]"
        return reply, {"prompt_tokens": 20, "completion_tokens": 8}


def write_labels(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, restval="")
        w.writeheader()
        w.writerows(rows)
    return str(path)


def label(tid, step, cat, **kw):
    return {"task_id": tid, "labeler": "final", "faulty_step": step, "category": cat, "confidence": "sure",
            "ambiguous_reason": SECRET_AMBIG, "notes": SECRET_NOTE, **kw}


@pytest.fixture
def tasks(task):
    return [{**task, "id": i} for i in (1, 2, 3)]


@pytest.fixture
def traces(tasks):
    return {t["id"]: failed_trace(t) for t in tasks}


@pytest.fixture
def labels(tmp_path):
    path = write_labels(tmp_path / "final.csv", [label(1, "1", "comprehension"), label(2, "NONE", "benchmark_issue"),
                                                 label(3, "FINAL", "format")])
    return ros.read_label_file(path)


def run(tasks, traces, labels, out, teacher=None, worker=None):
    teacher, worker = teacher or Teacher(), worker or Worker()
    rows, summary = ros.run(tasks, traces, labels, ros.label_models(lambda n: teacher, worker), str(out),
                            log=lambda *a: None)
    return rows, summary, teacher, worker


def test_notes_and_ambiguous_reason_never_reach_a_model(tasks, traces, labels, tmp_path):
    _, _, teacher, worker = run(tasks, traces, labels, tmp_path / "o")
    prompts = [m["content"] for llm in (teacher, worker) for p in llm.prompts for m in p]
    assert teacher.prompts and worker.prompts
    assert not any("SECRET" in p for p in prompts)
    assert all(ros.HUMAN_REASON in p[1]["content"] for p in teacher.prompts)
    # nor are they saved in the states, beyond the label's step and category
    states = (tmp_path / "o" / "states").glob("*.json")
    assert not any("SECRET" in s.read_text() for s in states)


def test_label_diagnosis_uses_step_and_category_only():
    d = ros.label_diagnosis({"faulty_step": "2", "category": "method", "notes": SECRET_NOTE,
                             "ambiguous_reason": SECRET_AMBIG, "confidence": "unsure"})
    assert (d["faulty_step"], d["category"], d["reason"]) == (2, "method", ros.HUMAN_REASON)
    assert "SECRET" not in json.dumps(d)
    assert ros.label_diagnosis({"faulty_step": "FINAL", "category": "format"})["faulty_step"] == "FINAL"


def test_outcomes_step_none_and_final(tasks, traces, labels, tmp_path):
    rows, summary, teacher, _ = run(tasks, traces, labels, tmp_path / "o")
    by = {r["task_id"]: r for r in rows}
    assert by[1]["recovered"] and by[1]["bucket"] == "code" and by[1]["decision"] == 1
    assert by[2]["status"] == "abstained" and not by[2]["repaired"] and by[2]["label_category"] == "benchmark_issue"
    assert by[3]["bucket"] == "final_answer" and by[3]["routes"] == ["diagnosis"]
    assert len(teacher.prompts) == 2  # task 1 and task 3; NONE makes no call
    assert summary["recovered"] == 1 and summary["abstained_by_none_label"] == 1
    assert summary["mean_tokens"]["diagnosis"] == 0 and summary["n_tasks"] == 3
    assert summary["diagnosis"] == "human label"


def test_none_abstains_even_on_a_format_only_failure(task, tmp_path):
    # The graph's vote rule would repair this answer line (test_graph); a NONE label abstains.
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is @mean_f 20.0"
    labels = ros.read_label_file(write_labels(tmp_path / "l.csv", [label(1, "NONE", "budget")]))
    rows, _, _, _ = run([task], {1: trace}, labels, tmp_path / "o", teacher=NoCalls(), worker=NoCalls())
    assert rows[0]["status"] == "abstained"


def test_a_step_label_still_gets_the_v3_format_route(task, tmp_path):
    # As in graph attempt 1: a format-only failure goes to the FINAL repair whatever the diagnosis.
    trace = failed_trace(task)
    trace["final_answer"] = "The mean is @mean_f 20.0"
    labels = ros.read_label_file(write_labels(tmp_path / "l.csv", [label(1, "1", "comprehension")]))
    rows, _, _, _ = run([task], {1: trace}, labels, tmp_path / "o")
    assert rows[0]["routes"] == ["format_check"] and rows[0]["bucket"] == "final_answer"


def test_resume_makes_no_more_model_calls(tasks, traces, labels, tmp_path):
    first, _, _, _ = run(tasks, traces, labels, tmp_path / "o")
    again, _, _, _ = run(tasks, traces, labels, tmp_path / "o", teacher=NoCalls(), worker=NoCalls())
    strip = (lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows])
    assert strip(again) == strip(first)


def test_unfinished_label_file_is_refused(tmp_path):
    path = write_labels(tmp_path / "final.csv", [label(1, "1", "method"), {"task_id": 2}])
    with pytest.raises(SystemExit, match="2 have no faulty_step"):
        ros.read_label_file(path)


def test_labels_must_be_failures_of_the_split(tasks):
    labels = {1: {}, 3: {}}
    run_tasks, unlabeled = ros.labeled_failures(tasks, labels, "heldout")
    assert [t["id"] for t in run_tasks] == [1, 3] and unlabeled == [2]
    with pytest.raises(SystemExit, match="not failed heldout runs"):
        ros.labeled_failures(tasks, {1: {}, 99: {}}, "heldout")


def test_labels_digest_ignores_notes(tmp_path):
    a = ros.read_label_file(write_labels(tmp_path / "a.csv", [label(1, "1", "method")]))
    b = ros.read_label_file(write_labels(tmp_path / "b.csv", [label(1, "1", "method", notes="other")]))
    c = ros.read_label_file(write_labels(tmp_path / "c.csv", [label(1, "2", "method")]))
    assert ros.labels_digest(a) == ros.labels_digest(b) != ros.labels_digest(c)

