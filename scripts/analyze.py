"""Final analysis: every method's results -> results/tables/*.csv and results/figures/*.png.

One command, from the repo root (no GPU, no models):
    python -m scripts.analyze                 # held-out (the reported numbers)
    python -m scripts.analyze --split dev     # the same on dev, to try it out

The loaders read every method's committed results into one per-task table
(results/tables/per_task_<split>.csv). From it: cost per task (cost_<split>.csv), recovery with
bootstrap 95% CIs (recovery_<split>.csv), exact McNemar tests with Holm-adjusted p-values
(mcnemar_<split>.csv), the harm-mode counts (harm_<split>.csv), and two figures
(results/figures/recovery_<split>.png, recovery_vs_tokens_<split>.png). A step whose inputs are
missing is skipped with a message, so the command always runs to the end and writes what it can.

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

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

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
    # the held-out baselines (run 2026-12-02 with --split heldout) are committed here, in
    # results/baselines/qwen3-8b_heldout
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


# ---- statistics, tables and figures -------------------------------------------------------------

def bootstrap_ci(values, n_boot=10_000, seed=0, level=0.95):
    """Mean of a 0/1 (or numeric) array with a percentile bootstrap CI: (mean, low, high).

    Resamples the tasks with replacement n_boot times (numpy.random.default_rng(seed)) and takes
    the (1-level)/2 and 1-(1-level)/2 percentiles of the resampled means. The seed is fixed, so
    the tables are reproducible. An empty input gives (nan, nan, nan).
    """
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.percentile(means, [100 * tail, 100 * (1 - tail)])
    return float(x.mean()), float(low), float(high)


def mcnemar(a, b):
    """Exact McNemar test on paired 0/1 outcomes: {"n", "a_only", "b_only", "p"}.

    a_only = tasks a recovers and b does not, b_only the reverse. The exact two-sided p-value is
    the binomial test of a_only out of a_only + b_only at 0.5; p = 1.0 when a_only + b_only == 0.
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"mcnemar needs paired outcomes; got {a.size} and {b.size}")
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if a_only + b_only == 0 else min(1.0, float(binomtest(a_only, a_only + b_only, 0.5).pvalue))
    return {"n": int(a.size), "a_only": a_only, "b_only": b_only, "p": p}


def max_attempts(method):
    """The attempt budget a method row stands for: agentreplay_cap3 -> 3, restart+fmt@1 -> 1."""
    return int(method.rsplit("cap", 1)[1]) if method.startswith("agentreplay") else int(method.rsplit("@", 1)[1])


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


RECOVERY_COLUMNS = ["method", "max_attempts", "n", "recovered", "recovery", "ci_low", "ci_high"]


def recovery_table(per_task):
    """One row per method: max_attempts, n, recovered, recovery, ci_low, ci_high
    -> results/tables/recovery_<split>.csv. Costs are in cost_table.

    recovery is the share of failed runs recovered, with a bootstrap 95% CI over tasks. Rows are
    in method_order() (AgentReplay first). max_attempts is the attempt budget, so agentreplay_cap1
    reads against the @1 rows and agentreplay_cap3 against the @3 rows.
    """
    out = []
    for method in method_order(per_task.method.unique()):
        rec = per_task.loc[per_task.method == method, "recovered"].astype(bool).to_numpy()
        mean, low, high = bootstrap_ci(rec)
        out.append({"method": method, "max_attempts": max_attempts(method), "n": len(rec),
                    "recovered": int(rec.sum()), "recovery": round(mean, 3), "ci_low": round(low, 3),
                    "ci_high": round(high, 3)})
    return pd.DataFrame(out, columns=RECOVERY_COLUMNS)


MCNEMAR_COLUMNS = ["reference", "method", "n", "reference_recovered", "method_recovered", "reference_only",
                   "method_only", "p", "p_holm"]


def mcnemar_table(per_task, reference=REFERENCE):
    """Exact McNemar tests -> results/tables/mcnemar_<split>.csv.

    Every other method against AgentReplay cap 1 (the reference), plus agentreplay_cap3 against
    the <baseline>@3 rows (the same attempt budget). reference_only = tasks only the reference
    recovers, method_only = tasks only the other method recovers. p_holm is Holm-adjusted over
    all the rows of the table (one family), so it is conservative; p is unadjusted.
    """
    methods = method_order(per_task.method.unique())
    pairs = [(reference, m) for m in methods if m != reference]
    cap3 = "agentreplay_cap3"
    if reference == REFERENCE and cap3 in methods:
        pairs += [(cap3, m) for m in methods if not m.startswith("agentreplay") and max_attempts(m) == WITHIN]
    out = []
    for ref, method in pairs:
        x, y = paired(per_task, ref, method)
        t = mcnemar(x, y)
        out.append({"reference": ref, "method": method, "n": t["n"], "reference_recovered": int(x.sum()),
                    "method_recovered": int(y.sum()), "reference_only": t["a_only"],
                    "method_only": t["b_only"], "p": round(t["p"], 4)})
    table = pd.DataFrame(out, columns=MCNEMAR_COLUMNS)
    if len(table):
        table["p_holm"] = multipletests([r["p"] for r in out], method="holm")[1].round(4)
    return table


def harm_table(harm):
    """Harm mode -> results/tables/harm_<split>.csv, one row: n, correct_before, correct_after,
    fixed, broken, net, repaired_correct_runs, repaired_failed_runs, break_rate.

    fixed = failed runs the loop made correct, broken = correct runs it made wrong, net = fixed -
    broken. repaired_* count the runs the loop edited and replayed. break_rate = broken /
    correct_before. Held-out harm mode is the 50 failures plus 50 sampled correct runs
    (CHANGES.md 2026-12-01), so break_rate is per sampled correct run, not per run in the split.
    """
    before, after = harm.correct_before.astype(bool), harm.correct_after.astype(bool)
    repaired = harm.repaired.astype(bool)
    fixed, broken = int((~before & after).sum()), int((before & ~after).sum())
    return pd.DataFrame([{
        "n": len(harm), "correct_before": int(before.sum()), "correct_after": int(after.sum()),
        "fixed": fixed, "broken": broken, "net": fixed - broken,
        "repaired_correct_runs": int((before & repaired).sum()),
        "repaired_failed_runs": int((~before & repaired).sum()),
        "break_rate": round(broken / before.sum(), 3) if before.sum() else None}])


# Figure style: AgentReplay in blue, baselines in orange, +fmt variants lighter and hatched.
COLORS = {"agentreplay": "#257de0", "baseline": "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"


def _family(method):
    return "agentreplay" if method.startswith("agentreplay") else "baseline"


def _label(method, with_budget=True):
    """agentreplay_cap1 -> 'AgentReplay', restart+fmt@3 -> 'restart +fmt' (and '@3' with_budget)."""
    if method.startswith("agentreplay"):
        name = "AgentReplay"
        return f"{name} cap {max_attempts(method)}" if with_budget else name
    base, n = method.rsplit("@", 1)
    name = base.replace("+fmt", " +fmt").replace("teacher_restart", "teacher restart").replace("error_only", "error-only")
    return f"{name} @{n}" if with_budget else name


def _style(method):
    from matplotlib.colors import to_rgb
    color = COLORS[_family(method)]
    if "+fmt" in method:  # lighter fill, hatched in the full colour
        rgb = np.array(to_rgb(color))
        return {"facecolor": tuple(rgb + (1 - rgb) * 0.55), "edgecolor": color, "hatch": "////"}
    return {"facecolor": color, "edgecolor": color, "hatch": None}


def _axes_style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=COLORS["agentreplay"], edgecolor=COLORS["agentreplay"], label="AgentReplay"),
            Patch(**_style("restart@1"), label="baseline"),
            Patch(**_style("restart+fmt@1"), label="baseline + format check")]


def plot_recovery(table, path):
    """Bar chart of recovery with 95% CI error bars, one bar per method -> results/figures/recovery_<split>.png.

    One panel per attempt budget (1 attempt: agentreplay_cap1 and the @1 rows; 3 attempts:
    agentreplay_cap3 and the @3 rows; then any @k), sharing the y axis, so each panel compares
    methods at the same budget. AgentReplay in blue, baselines in orange, +fmt lighter and hatched.
    """
    import matplotlib.pyplot as plt
    budgets = sorted(table.max_attempts.unique())
    sizes = [int((table.max_attempts == b).sum()) for b in budgets]
    fig, axes = plt.subplots(1, len(budgets), sharey=True, squeeze=False,
                             figsize=(1.4 + 0.42 * sum(sizes), 3.8), gridspec_kw={"width_ratios": sizes})
    for ax, budget in zip(axes[0], budgets):
        rows = table[table.max_attempts == budget]
        x = np.arange(len(rows))
        for i, (_, r) in enumerate(rows.iterrows()):
            ax.bar(x[i], r.recovery, width=0.72, linewidth=0.8, **_style(r.method))
        rec, low, high = (rows[c].to_numpy(dtype=float) for c in ("recovery", "ci_low", "ci_high"))
        ax.errorbar(x, rec, yerr=np.vstack([rec - low, high - rec]), fmt="none", ecolor=INK_2, elinewidth=1,
                    capsize=2.5)
        ax.set_xticks(x, [_label(m, with_budget=False) for m in rows.method], rotation=40, ha="right")
        ax.set_title(f"{budget} attempt{'s' if budget > 1 else ''}", fontsize=9, color=INK)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        _axes_style(ax)
    axes[0][0].set_ylim(0, 1)
    axes[0][0].set_ylabel("recovery (share of failed runs)", color=INK, fontsize=9)
    n = int(table.n.max())
    fig.suptitle(f"Recovery of the {n} failed runs, with bootstrap 95% CIs", x=0.01, y=0.98, ha="left",
                 fontsize=10, color=INK)
    fig.legend(handles=_legend_handles(), loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


def _place_labels(ax, points, labels, fontsize=7):
    """Put each label next to its point, trying a few offsets so labels don't overlap each other
    or any marker."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    taken = []  # display-space boxes already used: every marker, then each placed label
    for x, y in points:
        px, py = ax.transData.transform((x, y))
        taken.append(Bbox.from_extents(px - 7, py - 7, px + 7, py + 7))
    offsets = [(8, -3, "left"), (-8, -3, "right"), (0, 9, "center"), (0, -15, "center"), (8, 6, "left"),
               (-8, 6, "right"), (8, -12, "left"), (-8, -12, "right"), (0, 18, "center"), (0, -24, "center"),
               (14, 14, "left"), (-14, 14, "right"), (14, -20, "left"), (-14, -20, "right")]
    for (x, y), text in zip(points, labels):
        for dx, dy, ha in offsets:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                            fontsize=fontsize, color=INK)
            box = t.get_window_extent(renderer).expanded(1.04, 1.2)
            if not any(box.overlaps(b) for b in taken) and ax.bbox.contains(box.x0, box.y0) \
                    and ax.bbox.contains(box.x1, box.y1):
                taken.append(box)
                break
            t.remove()
        else:  # nothing free: first offset
            dx, dy, ha = offsets[0]
            ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=fontsize,
                        color=INK)


def plot_recovery_vs_tokens(table, path):
    """Scatter: x = mean tokens per task (log), y = recovery (with CI bars), one labelled point per method
    -> results/figures/recovery_vs_tokens_<split>.png.

    `table` is recovery_table's output with cost_table's mean_tokens joined on (main does this).
    Circles are 1-attempt rows, squares 3 attempts, triangles any other k; a thin line joins the
    budgets of the same method. AgentReplay in blue, baselines in orange, +fmt open markers.
    """
    import matplotlib.pyplot as plt
    if "mean_tokens" not in table:
        raise ValueError("plot_recovery_vs_tokens needs a mean_tokens column (join cost_table on method)")
    t = table.dropna(subset=["mean_tokens"])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    markers = {1: "o", WITHIN: "s"}
    for name, g in t.groupby(t.method.map(lambda m: _label(m, with_budget=False)), sort=False):
        g = g.sort_values("max_attempts")
        color = COLORS[_family(g.method.iloc[0])]
        if len(g) > 1:
            ax.plot(g.mean_tokens, g.recovery, color=color, linewidth=1, alpha=0.5, zorder=1)
    for _, r in t.iterrows():
        color = COLORS[_family(r.method)]
        top = 2 if _family(r.method) == "agentreplay" else 0  # AgentReplay drawn over a baseline at the same spot
        ax.errorbar(r.mean_tokens, r.recovery, yerr=[[r.recovery - r.ci_low], [r.ci_high - r.recovery]],
                    fmt="none", ecolor=color, elinewidth=1, alpha=0.45, capsize=0, zorder=2 + top)
        ax.scatter(r.mean_tokens, r.recovery, s=42, marker=markers.get(r.max_attempts, "^"), zorder=3 + top,
                   facecolor="white" if "+fmt" in r.method else color, edgecolor=color, linewidth=1.6)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    lo, hi = t.mean_tokens.min(), t.mean_tokens.max()
    ax.set_xlim(lo / 1.6, hi * 1.9)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if str(int(v))[0] in "25" else ""))
    ax.set_xlabel("mean tokens per task (log scale)", color=INK, fontsize=9)
    ax.set_ylabel("recovery (share of failed runs)", color=INK, fontsize=9)
    ax.tick_params(which="minor", colors=INK_2, labelcolor=INK, labelsize=8)
    _axes_style(ax)
    ax.grid(axis="x", which="major", color=GRID, linewidth=0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor=COLORS["agentreplay"],
                      markeredgecolor=COLORS["agentreplay"], label="AgentReplay"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor=COLORS["baseline"],
                      markeredgecolor=COLORS["baseline"], label="baseline"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=COLORS["baseline"],
                      label="baseline + format check"),
               Line2D([], [], marker="o", linestyle="", color=INK_2, label="1 attempt"),
               Line2D([], [], marker="s", linestyle="", color=INK_2, label=f"{WITHIN} attempts")]
    if (~t.max_attempts.isin(markers)).any():
        handles.append(Line2D([], [], marker="^", linestyle="", color=INK_2, label="k attempts"))
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.5, ncol=2)
    ax.set_title(f"Recovery against cost ({int(t.n.max())} failed runs; bars: bootstrap 95% CIs)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    _place_labels(ax, list(zip(t.mean_tokens, t.recovery)), [_label(m) for m in t.method])
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Wrote {path}")


# ---- main ------------------------------------------------------------------------------------------

def run_step(name, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError:
        print(f"  {name} is not implemented; skipped")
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
        path = os.path.join(tables, f"recovery_{args.split}.csv")
        table.to_csv(path, index=False)
        print(f"Wrote {path}")
        run_step("plot_recovery", plot_recovery, table, os.path.join(figures, f"recovery_{args.split}.png"))
        run_step("plot_recovery_vs_tokens", plot_recovery_vs_tokens,
                 table.merge(cost[["method", "mean_tokens"]], on="method", how="left"),
                 os.path.join(figures, f"recovery_vs_tokens_{args.split}.png"))
    if REFERENCE in set(per_task.method):
        mc = run_step("mcnemar_table", mcnemar_table, per_task)
        if mc is not None:
            path = os.path.join(tables, f"mcnemar_{args.split}.csv")
            mc.to_csv(path, index=False)
            print(f"Wrote {path}")
    else:
        print(f"  no {REFERENCE} results yet; McNemar skipped")
    harm = load_harm(args.split, args.root)
    if harm is None:
        print(f"  missing: {graph_dir(args.split, 'harm', 1, args.root)}; harm table skipped")
    else:
        ht = run_step("harm_table", harm_table, harm)
        if ht is not None:
            path = os.path.join(tables, f"harm_{args.split}.csv")
            ht.to_csv(path, index=False)
            print(f"Wrote {path}")
    print("Done.")


if __name__ == "__main__":
    main()
