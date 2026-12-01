"""Final analysis: every method's results -> results/tables/*.csv and results/figures/*.png.

One command, from the repo root (no GPU, no models):
    python -m scripts.analyze                 # held-out (the reported numbers)
    python -m scripts.analyze --split dev     # the same on dev, to try it out

Status: the loaders are done. They read every method's committed results into one per-task
table, written to results/tables/per_task_<split>.csv. The statistics, tables and figures
are stubs marked "TODO (Shreya)". Each raises NotImplementedError until it is filled in, and
main() skips it with a message, so the command always runs to the end and writes what is ready.

Methods (one row per method and task in the per-task table):
    agentreplay_cap1     the repair loop, attempt cap 1 (primary metric)
    agentreplay_cap3     the repair loop, attempt cap 3 (upper bound)
    <baseline>@1         restart / error_only / teacher_restart, attempt 1 only (single attempt)
    <baseline>@3         recovered within its first 3 attempts, next to agentreplay_cap3; cost
                         summed over the attempts up to the first correct one, as if it stopped there
    <baseline>@k         the same within k attempts (k = attempts every task has), when k is not 3
                         (restart has 5)
    ...+fmt              the same with the format check on baseline outputs (format_check_baselines)
AgentReplay's own format check is part of the method, so the fair baseline comparison is with
the +fmt variants; the plain variants are kept for the ablation.

Columns: method, task_id, recovered (bool), tokens, seconds, llm_calls, tool_calls, attempts.
Harm mode is loaded separately (load_harm), one row per task with correct_before / correct_after.
"""
import argparse
import json
import os

import pandas as pd

from scripts.format_check_baselines import with_format_check
from scripts.run_baselines import read_rows

RUN_NAMES = {"dev": "qwen3-8b_20261106-0703", "heldout": "qwen3-8b_heldout"}
BASELINES = ("restart", "error_only", "teacher_restart")
REFERENCE = "agentreplay_cap1"
WITHIN = 3  # baselines' within-n row that sits next to agentreplay_cap3
COLUMNS = ["method", "task_id", "recovered", "tokens", "seconds", "llm_calls", "tool_calls", "attempts"]


def graph_dir(split, mode, cap, root="results"):
    name = f"{split}_{mode}_cap{cap}" + ("_sample50" if split == "heldout" and mode == "harm" else "")
    return os.path.join(root, "graph", name)


def baselines_dir(split, root="results"):
    # TODO (Shreya): scripts/run_baselines.py refuses held-out tasks today; once the held-out
    # baselines run, check they are written here (results/baselines/qwen3-8b_heldout).
    return os.path.join(root, "baselines", RUN_NAMES[split])


# ---- loaders (done) ----------------------------------------------------------------------------

def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_graph(run_dir, method):
    """outcomes.jsonl of an oracle run_graph folder -> per-task rows (None if the folder is missing)."""
    path = os.path.join(run_dir, "outcomes.jsonl")
    if not os.path.exists(path):
        return None
    rows = []
    for r in _read_jsonl(path):
        rows.append({"method": method, "task_id": r["task_id"], "recovered": bool(r["recovered"]),
                     "tokens": r["tokens"]["total"],
                     "seconds": (r.get("seconds") or {}).get("total"),       # None in runs before seconds
                     "llm_calls": (r.get("llm_calls") or {}).get("total"),
                     "tool_calls": r.get("tool_calls"), "attempts": r["n_attempts"]})
    return rows


def _attempt_rows(base_dir, method, fmt):
    attempts = read_rows(os.path.join(base_dir, f"{method}.jsonl"))
    if not fmt:
        latest = {}
        for r in attempts:
            if r.get("harness_error") is None:
                latest[(r["task_id"], r["attempt"])] = r
        return [latest[k] for k in sorted(latest)]
    checks = read_rows(os.path.join(base_dir, f"{method}_format_check.jsonl"))
    rows, unchecked = with_format_check(attempts, checks)
    if unchecked:
        print(f"  warning: {method}: {unchecked} failed attempts have no format-check row")
    return rows


def load_baseline(base_dir, method, fmt=False):
    """One baseline -> (single-attempt rows, within-n rows, k); (None, None, 0) if it has no results
    (or, with fmt, no format-check rows). k is the number of attempts every task has. Within-n rows
    are made for n = 3 (WITHIN) and n = k, where 1 < n <= k."""
    if not os.path.exists(os.path.join(base_dir, f"{method}.jsonl")):
        return None, None, 0
    if fmt and not os.path.exists(os.path.join(base_dir, f"{method}_format_check.jsonl")):
        return None, None, 0
    by_task = {}
    for r in _attempt_rows(base_dir, method, fmt):
        by_task.setdefault(r["task_id"], {})[r["attempt"]] = r
    k = 0
    while by_task and all((k + 1) in a for a in by_task.values()):
        k += 1
    name = method + ("+fmt" if fmt else "")

    def row(label, tid, used):
        return {"method": label, "task_id": tid, "recovered": any(r["correct"] for r in used),
                **{c: sum(r[c] for r in used) for c in ("tokens", "seconds", "llm_calls", "tool_calls")},
                "attempts": len(used)}

    single, within = [], []
    for tid, a in sorted(by_task.items()):
        if 1 in a:
            single.append(row(f"{name}@1", tid, [a[1]]))
        for n in sorted({WITHIN, k}):
            if not 1 < n <= k:  # with n == 1, within-n is the single attempt
                continue
            used = []
            for m in range(1, n + 1):
                used.append(a[m])
                if a[m]["correct"]:
                    break
            within.append(row(f"{name}@{n}", tid, used))
    within.sort(key=lambda r: (int(r["method"].rsplit("@", 1)[1]), r["task_id"]))
    return single, within, k


def load_all(split, root="results"):
    """Every oracle method's per-task rows for `split` in one DataFrame. Missing inputs are skipped."""
    rows = []
    for cap in (1, 3):
        d = graph_dir(split, "oracle", cap, root)
        got = load_graph(d, f"agentreplay_cap{cap}")
        print(f"  {'found' if got else 'missing'}: {d}")
        rows += got or []
    b = baselines_dir(split, root)
    for method in BASELINES:
        for fmt in (False, True):
            single, within, k = load_baseline(b, method, fmt)
            label = f"{os.path.join(b, method)}.jsonl" + (" +format check" if fmt else "")
            print(f"  {'found' if single else 'missing'}: {label}" + (f" ({k} complete attempts)" if single else ""))
            rows += (single or []) + (within or [])
    return pd.DataFrame(rows, columns=COLUMNS)


def load_harm(split, root="results"):
    """Harm-mode outcomes -> DataFrame (task_id, correct_before, correct_after, effect, repaired, tokens)."""
    path = os.path.join(graph_dir(split, "harm", 1, root), "outcomes.jsonl")
    if not os.path.exists(path):
        return None
    return pd.DataFrame([{"task_id": r["task_id"], "correct_before": r["correct_before"],
                          "correct_after": r["correct_after"], "effect": r["effect"], "repaired": r["repaired"],
                          "tokens": r["tokens"]["total"]} for r in _read_jsonl(path)])


def paired(per_task, a, b):
    """Recovered flags of methods a and b on the tasks both have, aligned by task_id."""
    x = per_task[per_task.method == a].set_index("task_id").recovered
    y = per_task[per_task.method == b].set_index("task_id").recovered
    both = x.index.intersection(y.index)
    if len(both) != max(len(x), len(y)):
        print(f"  warning: {a} has {len(x)} tasks, {b} {len(y)}; comparing on the {len(both)} shared")
    return x.loc[both].astype(bool), y.loc[both].astype(bool)


# ---- statistics, tables and figures (TODO, Shreya) -----------------------------------------------

def bootstrap_ci(values, n_boot=10_000, seed=0, level=0.95):
    """Mean of a 0/1 (or numeric) array with a percentile bootstrap CI: (mean, low, high).

    TODO (Shreya): resample tasks with replacement (numpy.random.default_rng(seed)), n_boot
    times, and take the (1-level)/2 and 1-(1-level)/2 percentiles of the resampled means.
    Fixed seed, so the tables are reproducible. Test: all-ones input gives (1, 1, 1).
    """
    raise NotImplementedError("bootstrap_ci")


def mcnemar(a, b):
    """Exact McNemar test on paired 0/1 outcomes: {"n", "a_only", "b_only", "p"}.

    TODO (Shreya): a_only = tasks a recovers and b does not, b_only the reverse; the exact
    two-sided p-value is the binomial test of a_only out of a_only + b_only at 0.5
    (scipy.stats.binomtest(...).pvalue, or statsmodels' mcnemar(exact=True)). p = 1.0 when
    a_only + b_only == 0.
    """
    raise NotImplementedError("mcnemar")


def method_order(methods):
    """AgentReplay first (cap 1, cap 3), then each baseline: plain before +fmt, @1 before @3 before @k."""
    def key(m):
        if m.startswith("agentreplay"):
            return (0, m)
        base, n = m.rsplit("@", 1)
        name, fmt = base.removesuffix("+fmt"), base.endswith("+fmt")
        order = BASELINES.index(name) if name in BASELINES else len(BASELINES)
        return (1, order, fmt, int(n))
    return sorted(methods, key=key)


COST_COLUMNS = ("tokens", "llm_calls", "tool_calls", "seconds")


def cost_table(per_task):
    """Mean cost per task for every method -> results/tables/cost_<split>.csv.

    One row per method: n_tasks, then mean_tokens, mean_llm_calls, mean_tool_calls and mean_seconds
    per task. For AgentReplay a task's cost covers diagnosis, repair and replay (all attempts it used);
    for a baseline row, the attempts it counts (one, or up to the first correct one within n). A
    mean leaves out tasks without that value (runs made before seconds, LLM calls and tool calls
    were recorded); n_<column> says how many tasks it is over, and it is empty if none have it.
    """
    out = []
    for method in method_order(per_task.method.unique()):
        g = per_task[per_task.method == method]
        row = {"method": method, "n_tasks": len(g)}
        for c in COST_COLUMNS:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            row[f"mean_{c}"] = round(vals.mean(), 1) if len(vals) else None
            row[f"n_{c}"] = len(vals)
        out.append(row)
    return pd.DataFrame(out, columns=["method", "n_tasks"] + [f"{p}_{c}" for c in COST_COLUMNS
                                                              for p in ("mean", "n")])


def recovery_table(per_task):
    """One row per method: n, recovered, recovery, ci_low, ci_high -> results/tables/recovery_<split>.csv.
    Costs are in cost_table.

    TODO (Shreya): group per_task by method; recovery and its CI from bootstrap_ci. Order the
    rows with method_order() (AgentReplay first). Compare agentreplay_cap3 with the <baseline>@3
    rows and agentreplay_cap1 with the @1 rows.
    """
    raise NotImplementedError("recovery_table")


def mcnemar_table(per_task, reference=REFERENCE):
    """McNemar of every other method against AgentReplay cap 1 -> results/tables/mcnemar_<split>.csv.

    TODO (Shreya): for each method != reference, x, y = paired(per_task, reference, method);
    one row with mcnemar(x, y). Decide whether to correct for multiple comparisons (Holm is
    simple: statsmodels.stats.multitest.multipletests(method="holm")) and say so in the README.
    """
    raise NotImplementedError("mcnemar_table")


def harm_table(harm):
    """Harm mode -> results/tables/harm_<split>.csv: n, correct_before, correct_after, fixed, broken,
    net, repaired correct runs, repaired failed runs.

    TODO (Shreya): counts from load_harm(); note in the README that held-out harm mode is the
    50 failures + 50 sampled correct runs (CHANGES.md 2026-12-01), so break rates are per
    sampled correct run, not per run in the split.
    """
    raise NotImplementedError("harm_table")


def plot_recovery(table, path):
    """Bar chart of recovery with 95% CI error bars, one bar per method -> results/figures/recovery_<split>.png.

    TODO (Shreya): matplotlib, from recovery_table's output; AgentReplay bars in one colour,
    baselines in another, +fmt variants hatched or lighter. Label the y axis "recovery (share of
    failed runs)", 0 to 1.
    """
    raise NotImplementedError("plot_recovery")


def plot_recovery_vs_tokens(table, path):
    """Scatter: x = mean tokens per task, y = recovery (with CI bars), one labelled point per method
    -> results/figures/recovery_vs_tokens_<split>.png.

    TODO (Shreya): from recovery_table's output. A log x axis may read better (restart@1 vs
    agentreplay_cap3 spans an order of magnitude).
    """
    raise NotImplementedError("plot_recovery_vs_tokens")


# ---- main ------------------------------------------------------------------------------------------

def run_step(name, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError:
        print(f"  TODO (Shreya): {name} is not implemented yet; skipped")
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout", choices=tuple(RUN_NAMES))
    ap.add_argument("--root", default="results", help="results folder to read and write")
    args = ap.parse_args(argv)
    tables, figures = os.path.join(args.root, "tables"), os.path.join(args.root, "figures")
    os.makedirs(tables, exist_ok=True)
    os.makedirs(figures, exist_ok=True)

    print(f"Loading {args.split} results:")
    per_task = load_all(args.split, args.root)
    path = os.path.join(tables, f"per_task_{args.split}.csv")
    per_task.to_csv(path, index=False)
    print(f"Wrote {path} ({len(per_task)} rows, methods: {sorted(per_task.method.unique())})")
    if per_task.empty:
        print("No results to analyze.")
        return

    cost = cost_table(per_task)
    path = os.path.join(tables, f"cost_{args.split}.csv")
    cost.to_csv(path, index=False)
    print(f"Wrote {path}")

    import matplotlib
    matplotlib.use("Agg")
    table = run_step("recovery_table", recovery_table, per_task)
    if table is not None:
        table.to_csv(os.path.join(tables, f"recovery_{args.split}.csv"), index=False)
        run_step("plot_recovery", plot_recovery, table, os.path.join(figures, f"recovery_{args.split}.png"))
        run_step("plot_recovery_vs_tokens", plot_recovery_vs_tokens, table,
                 os.path.join(figures, f"recovery_vs_tokens_{args.split}.png"))
    if REFERENCE in set(per_task.method):
        mc = run_step("mcnemar_table", mcnemar_table, per_task)
        if mc is not None:
            mc.to_csv(os.path.join(tables, f"mcnemar_{args.split}.csv"), index=False)
    else:
        print(f"  no {REFERENCE} results yet; McNemar skipped")
    harm = load_harm(args.split, args.root)
    if harm is None:
        print(f"  missing: {graph_dir(args.split, 'harm', 1, args.root)}; harm table skipped")
    else:
        ht = run_step("harm_table", harm_table, harm)
        if ht is not None:
            ht.to_csv(os.path.join(tables, f"harm_{args.split}.csv"), index=False)
    print("Done.")


if __name__ == "__main__":
    main()
