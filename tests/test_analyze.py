"""scripts/analyze.py: the loaders, and that one command runs with the stubs. No models needed.

Run from the repo root:  python -m pytest tests -q
"""
import json
import os

import pandas as pd
import pytest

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


def test_one_command_writes_every_table_and_figure(tmp_path, capsys):
    write_jsonl(tmp_path / "graph" / "dev_oracle_cap1" / "outcomes.jsonl", [outcome(1, True), outcome(2, False)])
    write_jsonl(tmp_path / "graph" / "dev_harm_cap1" / "outcomes.jsonl", [
        {"task_id": 1, "correct_before": False, "correct_after": True, "effect": "fixed", "repaired": True,
         "tokens": {"total": 500}},
        {"task_id": 3, "correct_before": True, "correct_after": True, "effect": "unchanged", "repaired": False,
         "tokens": {"total": 300}}])
    write_jsonl(tmp_path / "baselines" / analyze.RUN_NAMES["dev"] / "restart.jsonl",
                [attempt(1, 1, False), attempt(2, 1, True)])
    analyze.main(["--split", "dev", "--root", str(tmp_path)])
    per_task = pd.read_csv(tmp_path / "tables" / "per_task_dev.csv")
    assert set(per_task.method) == {"agentreplay_cap1", "restart@1"}
    x, y = analyze.paired(per_task, "agentreplay_cap1", "restart@1")
    assert list(x) == [True, False] and list(y) == [False, True]
    for name in ("cost", "recovery", "mcnemar", "harm"):
        assert (tmp_path / "tables" / f"{name}_dev.csv").exists(), name
    for name in ("recovery", "recovery_vs_tokens"):
        assert (tmp_path / "figures" / f"{name}_dev.png").stat().st_size > 10_000, name
    assert "not implemented" not in capsys.readouterr().out


# ---- statistics ----------------------------------------------------------------------------------

def test_bootstrap_ci_all_ones_all_zeros_and_empty():
    assert analyze.bootstrap_ci([1] * 20) == (1, 1, 1)
    assert analyze.bootstrap_ci([0] * 20) == (0, 0, 0)
    assert all(v != v for v in analyze.bootstrap_ci([]))  # nan


def test_bootstrap_ci_is_reproducible_and_brackets_the_mean():
    values = [True] * 11 + [False] * 39  # 11/50, like AgentReplay cap 1 on held-out
    mean, low, high = analyze.bootstrap_ci(values)
    assert mean == 0.22 and low < mean < high
    assert 0.08 < low < 0.14 and 0.30 < high < 0.36  # normal approximation: 0.22 +- 0.115
    assert analyze.bootstrap_ci(values) == (mean, low, high)  # fixed seed
    spread = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]  # numeric values: another seed moves the bounds
    assert analyze.bootstrap_ci(spread, seed=1) != analyze.bootstrap_ci(spread, seed=0)


def test_mcnemar_counts_and_exact_p():
    a = [True, True, True, False, False, True]
    b = [False, False, False, False, True, True]
    t = analyze.mcnemar(a, b)
    assert (t["n"], t["a_only"], t["b_only"]) == (6, 3, 1)
    assert abs(t["p"] - 0.625) < 1e-9  # two-sided binomial: P(X <= 1 or X >= 3 | 4, 0.5) = 10/16


def test_mcnemar_no_discordant_pairs_and_unpaired_input():
    assert analyze.mcnemar([True, False], [True, False])["p"] == 1.0
    assert analyze.mcnemar([1] * 10, [0] * 10)["p"] < 0.002  # 10 vs 0: 2 / 2**10
    try:
        analyze.mcnemar([True], [True, False])
    except ValueError:
        pass
    else:
        raise AssertionError("unpaired outcomes should raise")


def test_max_attempts():
    assert [analyze.max_attempts(m) for m in ("agentreplay_cap1", "agentreplay_cap3", "restart@1",
                                              "teacher_restart+fmt@3", "restart@5")] == [1, 3, 1, 3, 5]


# ---- tables -----------------------------------------------------------------------------------------

def per_task_frame(outcomes):
    """{method: [recovered per task]} -> a per-task DataFrame with tasks 1..n."""
    return pd.DataFrame([{"method": m, "task_id": i + 1, "recovered": bool(r), "tokens": 100, "seconds": 1.0,
                          "llm_calls": 1, "tool_calls": 1, "attempts": 1}
                         for m, rec in outcomes.items() for i, r in enumerate(rec)], columns=analyze.COLUMNS)


def test_recovery_table():
    per_task = per_task_frame({"restart@1": [1, 0, 0, 0], "agentreplay_cap3": [1, 1, 1, 0],
                               "agentreplay_cap1": [1, 1, 0, 0], "restart@3": [1, 1, 0, 0]})
    t = analyze.recovery_table(per_task)
    assert list(t.columns) == analyze.RECOVERY_COLUMNS
    assert list(t.method) == ["agentreplay_cap1", "agentreplay_cap3", "restart@1", "restart@3"]
    assert list(t.max_attempts) == [1, 3, 1, 3]
    assert list(t.recovered) == [2, 3, 1, 2] and list(t.recovery) == [0.5, 0.75, 0.25, 0.5]
    assert (t.ci_low <= t.recovery).all() and (t.recovery <= t.ci_high).all()


def test_mcnemar_table_compares_with_cap1_and_cap3_with_the_at3_rows():
    per_task = per_task_frame({"agentreplay_cap1": [1, 1, 1, 0], "agentreplay_cap3": [1, 1, 1, 1],
                               "restart@1": [0, 0, 0, 0], "restart@3": [1, 0, 0, 1]})
    t = analyze.mcnemar_table(per_task)
    assert list(t.columns) == analyze.MCNEMAR_COLUMNS
    assert list(zip(t.reference, t.method)) == [
        ("agentreplay_cap1", "agentreplay_cap3"), ("agentreplay_cap1", "restart@1"),
        ("agentreplay_cap1", "restart@3"), ("agentreplay_cap3", "restart@3")]
    row = t.set_index(["reference", "method"]).loc[("agentreplay_cap1", "restart@1")]
    assert (row.n, row.reference_recovered, row.method_recovered, row.reference_only, row.method_only) == (
        4, 3, 0, 3, 0)
    assert row.p == 0.25 and (t.p_holm >= t.p).all() and (t.p_holm <= 1).all()


def test_mcnemar_table_holm():
    # two discordant-only comparisons (p = 2 / 2**8 each) and one with nothing discordant (p = 1)
    per_task = per_task_frame({"agentreplay_cap1": [1] * 8, "restart@1": [0] * 8, "error_only@1": [0] * 8,
                               "teacher_restart@1": [1] * 8})
    t = analyze.mcnemar_table(per_task).set_index("method")
    assert t.loc["restart@1", "p"] == round(2 / 2 ** 8, 4)
    assert t.loc["restart@1", "p_holm"] == round(3 * 2 / 2 ** 8, 4)  # smallest p times 3 comparisons
    assert t.loc["teacher_restart@1", "p_holm"] == 1.0


def test_harm_table():
    harm = pd.DataFrame([
        {"task_id": 1, "correct_before": False, "correct_after": True, "effect": "fixed", "repaired": True, "tokens": 1},
        {"task_id": 2, "correct_before": True, "correct_after": False, "effect": "broken", "repaired": True,
         "tokens": 1},
        {"task_id": 3, "correct_before": True, "correct_after": True, "effect": "unchanged", "repaired": True,
         "tokens": 1},
        {"task_id": 4, "correct_before": True, "correct_after": True, "effect": "unchanged", "repaired": False,
         "tokens": 1},
        {"task_id": 5, "correct_before": False, "correct_after": False, "effect": "unchanged", "repaired": False,
         "tokens": 1}])
    row = analyze.harm_table(harm).iloc[0].to_dict()
    assert row == {"n": 5, "correct_before": 3, "correct_after": 3, "fixed": 1, "broken": 1, "net": 0,
                   "repaired_correct_runs": 2, "repaired_failed_runs": 1, "break_rate": round(1 / 3, 3)}


def test_committed_heldout_graph_results():
    """The held-out repair-loop numbers in CHANGES.md (2026-12-02) come out of the tables."""
    per_task = analyze.load_all("heldout")
    t = analyze.recovery_table(per_task[per_task.method.str.startswith("agentreplay")]).set_index("method")
    assert (t.loc["agentreplay_cap1", "recovered"], t.loc["agentreplay_cap3", "recovered"]) == (11, 12)
    harm = analyze.harm_table(analyze.load_harm("heldout")).iloc[0]
    assert (harm.n, harm.correct_before, harm.correct_after, harm.fixed, harm.broken) == (100, 50, 52, 2, 0)
    assert (harm.repaired_correct_runs, harm.repaired_failed_runs) == (11, 16)


# ---- figures ----------------------------------------------------------------------------------------

def test_figures(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    per_task = per_task_frame({"agentreplay_cap1": [1, 0, 0], "agentreplay_cap3": [1, 1, 0],
                               "restart@1": [0, 0, 1], "restart+fmt@1": [1, 0, 1], "restart@3": [1, 0, 1],
                               "restart@5": [1, 1, 1]})
    table = analyze.recovery_table(per_task)
    analyze.plot_recovery(table, tmp_path / "bars.png")
    with_tokens = table.merge(analyze.cost_table(per_task)[["method", "mean_tokens"]], on="method")
    analyze.plot_recovery_vs_tokens(with_tokens, tmp_path / "scatter.png")
    assert (tmp_path / "bars.png").stat().st_size > 10_000 and (tmp_path / "scatter.png").stat().st_size > 10_000
    try:
        analyze.plot_recovery_vs_tokens(table, tmp_path / "no_tokens.png")
    except ValueError:
        pass
    else:
        raise AssertionError("the scatter needs mean_tokens")


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_loaders_match_the_committed_baseline_summaries(split):
    base = analyze.baselines_dir(split)
    if not os.path.exists(os.path.join(base, "restart.jsonl")):
        pytest.skip(f"no baseline rows committed in {base}")
    per_task = analyze.load_all(split)
    rate = per_task.groupby("method").recovered.mean().round(3)
    with open(os.path.join(base, "format_check_summary.json")) as f:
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
