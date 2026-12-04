"""RQ2 and RQ3 tables against the adjudicated labels (no GPU, no models).

Usage (from the repo root, once labels/final.csv is complete):
    python -m scripts.rq                              # held-out, labels/final.csv
    python -m scripts.rq --split dev --labels labels/dev_key.csv

RQ2, localization: for each diagnoser of the repair loop (14B forward, 14B backward, 8B forward)
and the 2-of-3 vote, from results/graph/<split>_oracle_cap1/outcomes.jsonl:
  - exact faulty_step accuracy against the labels, with a bootstrap 95% CI over tasks;
  - abstention rate: a diagnoser abstains when it answers NONE or gives no usable diagnosis, the
    vote when no step has 2 of 3 votes. An abstention counts as wrong, except that a diagnoser's
    NONE matches a NONE label (the vote never decides NONE, as in voting.vote);
  - the same accuracy (and CI) excluding the tasks labeled benchmark_issue.
RQ3, recovery by the final label's category: AgentReplay (cap 1 and cap 3), the oracle-step run
(results/oracle_step/<split>) if it exists, and the baselines once their row files are committed
(scripts/analyze.py's loaders, so they are picked up without changes here).
CIs come from scripts/analyze.py's bootstrap_ci (seed 0); until that is implemented, the CI
columns are left empty and a note is printed.
Writes results/tables/rq2.csv and rq3.csv (rq2_<split>.csv / rq3_<split>.csv for dev).
"""
import argparse
import collections
import os

import pandas as pd

from scripts import analyze
from scripts.agreement import CATEGORIES
from scripts.run_graph import DIAGNOSERS
from scripts.run_oracle_step import read_label_file

DIAGNOSER_NAMES = [f"{model.split(':')[1].upper()} {prompt}" for model, prompt in DIAGNOSERS]  # 14B forward, ...
VOTE = "vote (2 of 3)"
ABSTAIN = "abstain"
RQ2_COLUMNS = ["predictor", "n", "correct", "accuracy", "ci_low", "ci_high", "abstained", "abstention_rate",
               "n_excl_benchmark", "correct_excl_benchmark", "accuracy_excl_benchmark",
               "ci_low_excl_benchmark", "ci_high_excl_benchmark"]
RQ3_COLUMNS = ["method", "category", "n", "recovered", "recovery", "ci_low", "ci_high"]


def _pred(step):
    """A diagnosis or vote decision as a label string: "3", "FINAL", "NONE", or ABSTAIN for None."""
    return ABSTAIN if step is None else str(step)


def predictions(outcomes):
    """{predictor: {task_id: predicted faulty_step}} for the three diagnosers and the vote."""
    preds = {name: {} for name in DIAGNOSER_NAMES + [VOTE]}
    for r in outcomes:
        if len(r["faulty_steps"]) != len(DIAGNOSER_NAMES):
            raise ValueError(f"Task {r['task_id']}: {len(r['faulty_steps'])} diagnoses, expected {len(DIAGNOSER_NAMES)}.")
        for name, step in zip(DIAGNOSER_NAMES, r["faulty_steps"]):
            preds[name][r["task_id"]] = _pred(step)
        preds[VOTE][r["task_id"]] = _pred(r["decision"])
    return preds


def ci(values):
    """(low, high) from analyze.bootstrap_ci, or (None, None) while it is a TODO or there is no data."""
    if not len(values):
        return None, None
    try:
        _, low, high = analyze.bootstrap_ci(values)
    except NotImplementedError:
        return None, None
    return low, high


def rq2(labels, outcomes):
    preds = predictions(outcomes)
    tasks = sorted(labels)
    rows = []
    for name, p in preds.items():
        hits = [int(p[t] == labels[t]["faulty_step"]) for t in tasks]
        keep = [i for i, t in enumerate(tasks) if labels[t]["category"] != "benchmark_issue"]
        excl = [hits[i] for i in keep]
        abstained = sum(p[t] in (ABSTAIN, "NONE") for t in tasks)
        low, high = ci(hits)
        low_x, high_x = ci(excl)
        rows.append({"predictor": name, "n": len(tasks), "correct": sum(hits), "accuracy": _rate(sum(hits), len(hits)),
                     "ci_low": low, "ci_high": high, "abstained": abstained,
                     "abstention_rate": _rate(abstained, len(tasks)), "n_excl_benchmark": len(excl),
                     "correct_excl_benchmark": sum(excl), "accuracy_excl_benchmark": _rate(sum(excl), len(excl)),
                     "ci_low_excl_benchmark": low_x, "ci_high_excl_benchmark": high_x})
    return pd.DataFrame(rows, columns=RQ2_COLUMNS)


def _rate(a, b):
    return round(a / b, 3) if b else None


def _method_order(methods):
    ours = sorted(m for m in methods if m.startswith("agentreplay"))
    rest = [m for m in methods if m not in ours and m != "oracle_step"]
    return ours + (["oracle_step"] if "oracle_step" in methods else []) + analyze.method_order(rest)


def rq3(labels, per_task):
    """Recovery per method and final category, plus an "all" row per method."""
    df = per_task.copy()
    df["category"] = df.task_id.map(lambda t: labels[t]["category"])
    rows = []
    for method in _method_order(list(df.method.unique())):
        m = df[df.method == method]
        cats = [c for c in CATEGORIES if c in set(m.category)] + ["all"]
        for cat in cats:
            rec = (m if cat == "all" else m[m.category == cat]).recovered.astype(int).tolist()
            low, high = ci(rec)
            rows.append({"method": method, "category": cat, "n": len(rec), "recovered": sum(rec),
                         "recovery": _rate(sum(rec), len(rec)), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows, columns=RQ3_COLUMNS)


def load_per_task(split, root):
    """analyze.load_all's oracle methods, plus the oracle-step run if it exists."""
    per_task = analyze.load_all(split, root)
    d = os.path.join(root, "oracle_step", split)
    got = analyze.load_graph(d, "oracle_step")
    print(f"  {'found' if got else 'missing'}: {d}")
    return pd.concat([per_task, pd.DataFrame(got, columns=analyze.COLUMNS)], ignore_index=True) if got else per_task


def check_tasks(labels, ids, what):
    if set(ids) != set(labels):
        missing, extra = sorted(set(labels) - set(ids)), sorted(set(ids) - set(labels))
        raise SystemExit(f"{what} and the labels cover different tasks: labeled only {missing}, {what} only {extra}.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="heldout", choices=tuple(analyze.RUN_NAMES))
    ap.add_argument("--labels", default="labels/final.csv")
    ap.add_argument("--root", default="results", help="results folder to read and write")
    args = ap.parse_args(argv)
    labels = {t: {"faulty_step": r["faulty_step"], "category": r["category"]}
              for t, r in read_label_file(args.labels).items()}
    run_dir = analyze.graph_dir(args.split, "oracle", 1, args.root)
    outcomes = analyze._read_jsonl(os.path.join(run_dir, "outcomes.jsonl"))
    check_tasks(labels, [r["task_id"] for r in outcomes], run_dir)
    print(f"{len(labels)} labeled tasks ({args.labels}); categories: "
          f"{dict(collections.Counter(lab['category'] for lab in labels.values()))}")

    tables = os.path.join(args.root, "tables")
    os.makedirs(tables, exist_ok=True)
    suffix = "" if args.split == "heldout" else f"_{args.split}"
    t2 = rq2(labels, outcomes)
    t2.to_csv(os.path.join(tables, f"rq2{suffix}.csv"), index=False)
    print("\nRQ2: faulty_step accuracy against the final labels\n" + t2.to_string(index=False))

    print(f"\nLoading {args.split} results for RQ3:")
    per_task = load_per_task(args.split, args.root)
    for method, g in per_task.groupby("method"):
        check_tasks(labels, g.task_id.tolist(), method)
    t3 = rq3(labels, per_task)
    t3.to_csv(os.path.join(tables, f"rq3{suffix}.csv"), index=False)
    print("\nRQ3: recovery by final category\n" + t3.to_string(index=False))
    if t2.ci_low.isna().all():
        print("\nNote: the CI columns are empty until scripts/analyze.py's bootstrap_ci is implemented (TODO, Shreya).")
    print(f"\nWrote {tables}/rq2{suffix}.csv and rq3{suffix}.csv")


if __name__ == "__main__":
    main()
