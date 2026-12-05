"""scripts/finalize_labels.py: two sheets + adjudication -> labels/final.csv.

Run from the repo root:  python -m pytest tests -q
"""
import csv

import pytest

from scripts import finalize_labels as fl
from scripts.agreement import read_labels

HEADER = ["task_id", "labeler", "faulty_step", "category", "confidence", "ambiguous_reason", "notes", "minutes"]


def write_sheet(path, who, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for tid, step, cat, conf, note in rows:
            w.writerow([tid, who, step, cat, conf, "" if conf == "sure" else "two readings", note, ""])
    return str(path)


def write_adjudication(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "KC_label", "SR_label", "proposed_final", "reason"])
        w.writerows(rows)
    return str(path)


@pytest.fixture
def sheets(tmp_path):
    kc = write_sheet(tmp_path / "labels_KC.csv", "KC", [
        (300, "3", "data_handling", "unsure", "interpolation gives gold"),
        (740, "0", "code_error", "unsure", "never printed"),
        (12, "FINAL", "format", "sure", "bad key"),
        (13, "2", "method", "sure", "")])
    sr = write_sheet(tmp_path / "labels_SR.csv", "SR", [
        (12, "FINAL", "format", "sure", "wrong key name"),
        (13, "2", "method", "unsure", "wrong test"),
        (300, "NONE", "benchmark_issue", "sure", "gold not reproducible"),
        (740, "FINAL", "format", "unsure", "invented 12")])
    return tmp_path, kc, sr


def test_parse_label():
    assert fl.parse_label("3/data_handling") == ("3", "data_handling")
    assert fl.parse_label(" NONE / benchmark_issue (sure)") == ("NONE", "benchmark_issue")
    assert fl.parse_label("final/Format") == ("FINAL", "format")
    with pytest.raises(ValueError):
        fl.parse_label("3")


def test_final_sheet(sheets):
    tmp, kc, sr = sheets
    adj = write_adjudication(tmp / "adj.csv", [
        (300, "3/data_handling (unsure)", "NONE/benchmark_issue (sure)", "3/data_handling", "interpolation"),
        (740, "0/code_error (unsure)", "FINAL/format (unsure)", "0/code_error", "count never printed")])
    out = tmp / "final.csv"
    fl.main([kc, sr, adj, "--out", str(out)])
    final = read_labels(str(out))  # passes the guide's checks
    assert sorted(final) == [12, 13, 300, 740]
    assert {t: (r["faulty_step"], r["category"]) for t, r in final.items()} == {
        12: ("FINAL", "format"), 13: ("2", "method"), 300: ("3", "data_handling"), 740: ("0", "code_error")}
    assert {r["labeler"] for r in final.values()} == {"final"}
    assert final[12]["confidence"] == "sure" and final[12]["notes"] == "agreed; KC: bad key; SR: wrong key name"
    assert final[13]["confidence"] == "unsure" and final[13]["ambiguous_reason"] == "SR: two readings"
    assert final[300]["confidence"] == "unsure" and final[300]["notes"] == "adjudicated: interpolation"
    with open(out, newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == HEADER
        assert [int(r["task_id"]) for r in reader] == [12, 13, 300, 740]


def test_adjudication_must_cover_exactly_the_disagreements(sheets):
    tmp, kc, sr = sheets
    missing = write_adjudication(tmp / "adj.csv", [(300, "", "", "3/data_handling", "")])
    with pytest.raises(ValueError, match=r"missing \[740\]"):
        fl.finalize(read_labels(kc), read_labels(sr), fl.read_adjudication(missing))
    extra = write_adjudication(tmp / "adj2.csv", [(300, "", "", "3/data_handling", ""), (740, "", "", "0/code_error", ""),
                                                  (12, "", "", "FINAL/format", "")])
    with pytest.raises(ValueError, match=r"not a disagreement \[12\]"):
        fl.finalize(read_labels(kc), read_labels(sr), fl.read_adjudication(extra))


def test_adjudication_copy_must_match_the_sheets(sheets):
    tmp, kc, sr = sheets
    adj = write_adjudication(tmp / "adj.csv", [
        (300, "3/method (unsure)", "", "3/data_handling", ""), (740, "", "", "0/code_error", "")])
    with pytest.raises(ValueError, match="task 300: KC_label"):
        fl.finalize(read_labels(kc), read_labels(sr), fl.read_adjudication(adj))


def test_invalid_final_label_is_refused(sheets, tmp_path):
    tmp, kc, sr = sheets
    adj = write_adjudication(tmp / "adj.csv", [
        (300, "", "", "3/benchmark_issue", ""), (740, "", "", "0/code_error", "")])
    with pytest.raises(ValueError, match="NONE goes with"):
        fl.main([kc, sr, adj, "--out", str(tmp_path / "final.csv")])


def test_sheets_must_label_the_same_tasks(tmp_path):
    a = write_sheet(tmp_path / "a.csv", "KC", [(1, "1", "method", "sure", "")])
    b = write_sheet(tmp_path / "b.csv", "SR", [(2, "1", "method", "sure", "")])
    with pytest.raises(ValueError, match="different tasks"):
        fl.finalize(read_labels(a), read_labels(b), {})
