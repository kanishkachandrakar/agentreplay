"""scripts/analyze.py: the loaders, and that one command runs with the stubs. No models needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pandas as pd

from scripts import analyze


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def attempt(tid, n, correct, tokens=100):
    return {"task_id": tid, "attempt": n, "correct": correct, "tokens": tokens, "completion_tokens": 10,
            "seconds": 10.0, "llm_calls": 2, "tool_calls": 1, "harness_error": None}


def outcome(tid, recovered, seconds=5.0):
    return {"task_id": tid, "recovered": recovered, "tokens": {"total": 1000}, "n_attempts": 1, "tool_calls": 3,
            "llm_calls": {"total": 6}, "seconds": {"total": seconds}}


def test_within_k_stops_counting_cost_at_the_first_success(tmp_path):
    write_jsonl(tmp_path / "restart.jsonl", [attempt(1, 1, False), attempt(1, 2, True), attempt(1, 3, False),
                                             attempt(2, 1, False), attempt(2, 2, False), attempt(2, 3, False)])
    single, within, k = analyze.load_baseline(str(tmp_path), "restart")
    assert k == 3
    assert [(r["method"], r["recovered"], r["tokens"], r["attempts"]) for r in single] == [
        ("restart@1", False, 100, 1), ("restart@1", False, 100, 1)]
    assert [(r["method"], r["recovered"], r["tokens"], r["attempts"]) for r in within] == [
        ("restart@3", True, 200, 2), ("restart@3", False, 300, 3)]
    assert analyze.load_baseline(str(tmp_path), "error_only") == (None, None, 0)


def test_harness_errors_are_ignored_and_the_latest_row_wins(tmp_path):
    bad = {**attempt(1, 1, True), "harness_error": "boom"}
    write_jsonl(tmp_path / "restart.jsonl", [attempt(1, 1, False), bad])
    single, _, _ = analyze.load_baseline(str(tmp_path), "restart")
    assert [r["recovered"] for r in single] == [False]


def test_load_graph_and_runs_without_seconds(tmp_path):
    old = {k: v for k, v in outcome(2, False).items() if k not in ("seconds", "llm_calls", "tool_calls")}
    write_jsonl(tmp_path / "outcomes.jsonl", [outcome(1, True), old])
    rows = analyze.load_graph(str(tmp_path), "agentreplay_cap1")
    assert rows[0] == {"method": "agentreplay_cap1", "task_id": 1, "recovered": True, "tokens": 1000,
                       "seconds": 5.0, "llm_calls": 6, "tool_calls": 3, "attempts": 1}
    assert rows[1]["seconds"] is None and rows[1]["tool_calls"] is None
    assert analyze.load_graph(str(tmp_path / "nope"), "x") is None


def test_one_command_runs_with_the_stubs(tmp_path, capsys):
    write_jsonl(tmp_path / "graph" / "dev_oracle_cap1" / "outcomes.jsonl", [outcome(1, True), outcome(2, False)])
    write_jsonl(tmp_path / "baselines" / analyze.RUN_NAMES["dev"] / "restart.jsonl",
                [attempt(1, 1, False), attempt(2, 1, True)])
    analyze.main(["--split", "dev", "--root", str(tmp_path)])
    per_task = pd.read_csv(tmp_path / "tables" / "per_task_dev.csv")
    assert set(per_task.method) == {"agentreplay_cap1", "restart@1"}
    x, y = analyze.paired(per_task, "agentreplay_cap1", "restart@1")
    assert list(x) == [True, False] and list(y) == [False, True]
    assert (tmp_path / "tables" / "cost_dev.csv").exists()
    out = capsys.readouterr().out
    assert "TODO (Shreya): recovery_table" in out and "TODO (Shreya): mcnemar_table" in out


def test_loaders_match_the_committed_dev_baseline_summaries():
    per_task = analyze.load_all("dev")
    rate = per_task.groupby("method").recovered.mean().round(3)
    with open("results/baselines/qwen3-8b_20261106-0703/format_check_summary.json") as f:
        summary = json.load(f)
    for method in analyze.BASELINES:
        for variant, suffix in (("without_format_check", ""), ("with_format_check", "+fmt")):
            s = summary[method][variant]
            for n in {1, 3, s["complete_attempts"]}:
                assert rate[f"{method}{suffix}@{n}"] == s["recovery_within_k"][str(n)]


def test_within_3_sits_next_to_within_k(tmp_path):
    rows = [attempt(1, n, n == 4) for n in range(1, 6)] + [attempt(2, n, n == 2) for n in range(1, 6)]
    write_jsonl(tmp_path / "restart.jsonl", rows)
    _, within, k = analyze.load_baseline(str(tmp_path), "restart")
    assert k == 5
    assert [(r["method"], r["task_id"], r["recovered"], r["attempts"]) for r in within] == [
        ("restart@3", 1, False, 3), ("restart@3", 2, True, 2), ("restart@5", 1, True, 4), ("restart@5", 2, True, 2)]
    write_jsonl(tmp_path / "error_only.jsonl", [attempt(1, n, False) for n in (1, 2)])
    _, within, k = analyze.load_baseline(str(tmp_path), "error_only")
    assert k == 2 and {r["method"] for r in within} == {"error_only@2"}  # fewer than 3 attempts: no @3


def test_cost_table_means_and_missing_values():
    per_task = pd.DataFrame([
        {"method": "restart@1", "task_id": 1, "recovered": False, "tokens": 100, "seconds": 10.0, "llm_calls": 2,
         "tool_calls": 1, "attempts": 1},
        {"method": "restart@1", "task_id": 2, "recovered": True, "tokens": 300, "seconds": 20.0, "llm_calls": 4,
         "tool_calls": 3, "attempts": 1},
        {"method": "agentreplay_cap1", "task_id": 1, "recovered": True, "tokens": 1000, "seconds": None,
         "llm_calls": None, "tool_calls": None, "attempts": 1},
        {"method": "agentreplay_cap1", "task_id": 2, "recovered": False, "tokens": 2000, "seconds": 7.5,
         "llm_calls": 6, "tool_calls": 5, "attempts": 1}])
    t = analyze.cost_table(per_task).set_index("method")
    assert list(t.index) == ["agentreplay_cap1", "restart@1"]
    assert t.loc["restart@1", ["mean_tokens", "mean_llm_calls", "mean_tool_calls", "mean_seconds"]].tolist() == [
        200, 3, 2, 15]
    assert t.loc["agentreplay_cap1", "mean_tokens"] == 1500 and t.loc["agentreplay_cap1", "n_tokens"] == 2
    assert t.loc["agentreplay_cap1", "mean_seconds"] == 7.5 and t.loc["agentreplay_cap1", "n_seconds"] == 1


def test_method_order():
    methods = ["teacher_restart@1", "restart+fmt@3", "restart@5", "agentreplay_cap3", "restart@1", "restart@3",
               "error_only@1", "agentreplay_cap1", "restart+fmt@1"]
    assert analyze.method_order(methods) == ["agentreplay_cap1", "agentreplay_cap3", "restart@1", "restart@3",
                                             "restart@5", "restart+fmt@1", "restart+fmt@3", "error_only@1",
                                             "teacher_restart@1"]
