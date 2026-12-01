"""Tests for scripts/localization.py. No GPU, model or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pytest

from scripts.localization import main, majority, read_diagnoses, read_key, report, score, voted

HEADER = "task_id,labeler,faulty_step,category,confidence,ambiguous_reason,notes,minutes\n"


def key_file(tmp_path, rows):
    path = tmp_path / "key.csv"
    path.write_text(HEADER + "".join(r + "\n" for r in rows))
    return str(path)


def diag_folder(tmp_path, name, rows):
    folder = tmp_path / name
    folder.mkdir()
    with open(folder / "diagnoses.jsonl", "w") as f:
        for tid, step, cat in rows:
            f.write(json.dumps({"task_id": tid, "faulty_step": step, "category": cat,
                                "harness_error": None}) + "\n")
    return str(folder)


KEY = ["1,KC,0,data_handling,sure,,,",
       "2,KC,2,method,sure,,,",
       "3,KC,final,format,sure,,,",
       "4,KC,1,,,,,",          # step labeled, category not yet
       "5,KC,,,,,,",           # not labeled yet: skipped
       "6,KC,,,,,,"]


def three(tmp_path):
    a = diag_folder(tmp_path, "a", [(1, 0, "data_handling"), (2, 0, "data_handling"), (3, "FINAL", "format"), (4, 1, "method")])
    b = diag_folder(tmp_path, "b", [(1, 0, "comprehension"), (2, 2, "method"), (3, 1, "method"), (4, None, None)])
    c = diag_folder(tmp_path, "c", [(1, 1, "data_handling"), (2, 2, "method"), (3, 0, "method")])
    return [read_diagnoses(x) for x in (a, b, c)], (a, b, c)


def test_read_key_skips_unlabeled_and_normalizes(tmp_path):
    key, skipped = read_key(key_file(tmp_path, KEY))
    assert skipped == 2 and sorted(key) == [1, 2, 3, 4]
    assert key[3] == {"faulty_step": "FINAL", "category": "format"}
    assert key[4] == {"faulty_step": "1", "category": None}


def test_read_key_rejects_bad_labels(tmp_path):
    with pytest.raises(ValueError, match="line 2"):
        read_key(key_file(tmp_path, ["1,KC,step two,method,,,,"]))
    with pytest.raises(ValueError, match="unknown category"):
        read_key(key_file(tmp_path, ["1,KC,2,laziness,,,,"]))


def test_score_one_diagnoser(tmp_path):
    key, _ = read_key(key_file(tmp_path, KEY))
    (a, b, c), _ = three(tmp_path)
    s = score(key, a)
    assert s["n"] == 4 and s["step_correct"] == 3              # wrong only on task 2
    assert s["category_n"] == 3 and s["category_correct"] == 2  # task 4 has no category label
    assert (s["step0_predicted"], s["step0_correct"]) == (2, 1)
    assert (s["final_labeled"], s["final_correct"]) == (1, 1)
    assert (score(key, b)["final_labeled"], score(key, b)["final_correct"]) == (1, 0)  # said step 1
    assert s["confusion"][("0", "2")] == 1 and s["confusion"][("FINAL", "FINAL")] == 1
    s = score(key, c)  # no diagnosis for task 4: counted as wrong
    assert s["confusion"][("missing", "1")] == 1 and s["step_correct"] == 1
    assert score(key, b)["confusion"][("abstain", "1")] == 1


def test_majority(tmp_path):
    diags, _ = three(tmp_path)
    m = majority(diags)
    assert m[1] == {"faulty_step": "0", "category": "data_handling"}  # tie on category: first wins
    assert m[2] == {"faulty_step": "2", "category": "method"}
    assert m[3]["faulty_step"] == "no_majority"                      # FINAL, 1, 0
    assert m[4]["faulty_step"] == "no_majority"                      # one vote; abstain doesn't count
    key, _ = read_key(key_file(tmp_path, KEY))
    s = score(key, m)
    assert s["step_correct"] == 2 and s["category_correct"] == 2


def test_report_and_cli(tmp_path, capsys, monkeypatch):
    key = key_file(tmp_path, KEY)
    _, folders = three(tmp_path)
    text = report("a", score(read_key(key)[0], read_diagnoses(folders[0])))
    assert "faulty_step accuracy:    3/4 (75%)" in text and "step-0 predictions right: 1/2 (50%)" in text
    assert "FINAL labels found:      1/1 (100%)" in text
    monkeypatch.setattr("sys.argv", ["localization", key, *folders])
    main()
    out = capsys.readouterr().out
    assert "4 labeled tasks; 2 rows skipped" in out
    assert "== a ==" in out and "== c ==" in out and "== majority (at least 2 of 3) ==" in out


def test_cli_with_empty_key(tmp_path, capsys, monkeypatch):
    _, folders = three(tmp_path)
    monkeypatch.setattr("sys.argv", ["localization", key_file(tmp_path, ["1,KC,,,,,,"]), folders[0]])
    main()
    assert "0 labeled tasks; 1 rows skipped" in capsys.readouterr().out


def test_voted_matches_the_repair_loop_vote(tmp_path):
    a = diag_folder(tmp_path, "a", [(1, "NONE", None), (2, 1, "method"), (3, "FINAL", "format"), (4, 0, "code_error")])
    b = diag_folder(tmp_path, "b", [(1, "NONE", None), (2, 1, "data_handling"), (3, 2, "method"), (4, 1, "method")])
    c = diag_folder(tmp_path, "c", [(1, 2, "method"), (2, None, None), (3, "FINAL", "format"), (4, 2, "method")])
    ds = [read_diagnoses(f) for f in (a, b, c)]
    v = voted(ds)
    assert v[1] == {"faulty_step": "no_majority", "category": None}  # two NONE: vote() abstains
    assert majority(ds)[1]["faulty_step"] == "NONE"                   # majority() counts NONE as a vote
    assert v[2] == {"faulty_step": "1", "category": "method"}        # category of the first that named it
    assert v[3]["faulty_step"] == "FINAL"
    assert v[4]["faulty_step"] == "no_majority"


def test_main_prints_the_vote_line(tmp_path, capsys):
    a = diag_folder(tmp_path, "a", [(1, 0, "data_handling")])
    b = diag_folder(tmp_path, "b", [(1, 0, "data_handling")])
    main_args = [key_file(tmp_path, ["1,KC,0,data_handling,sure,,,"]), a, b]
    import sys
    old = sys.argv
    sys.argv = ["localization"] + main_args
    try:
        main()
    finally:
        sys.argv = old
    assert "voting.vote() (repair loop; NONE abstains)" in capsys.readouterr().out
