"""Error analysis for the report's Analysis section -> results/tables/error_analysis_<split>.csv and
results/tables/tokens_per_recovery_<split>.csv.

    python -m scripts.error_analysis              # held-out
    python -m scripts.error_analysis --split dev --labels labels/dev_key.csv

1. What the vote decided against the final labels, and how many of those runs AgentReplay cap 1
   recovered: overall and per final category (the vote names the labeled step / another step / abstains).
2. Tokens per recovered run for every method: mean tokens per task x tasks / recovered runs.
3. Running AgentReplay cap 1 and then teacher-restart +fmt (attempt 1) on what is still failing,
   against two teacher-restart +fmt attempts: does combining the two methods beat retrying the teacher?
"""
import argparse
import os

import pandas as pd

from scripts import analyze
from scripts.rq import ABSTAIN, _pred, check_tasks
from scripts.run_oracle_step import read_label_file

VOTE_ROWS = ("names the labeled step", "names another step", "abstains")
ERROR_COLUMNS = ["subset", "vote", "runs", "recovered"]
TOKEN_COLUMNS = ["method", "n", "recovered", "mean_tokens", "tokens_per_recovery"]


def vote_key(decision, label_step):
    pred = _pred(decision)
    if pred == ABSTAIN:
        return "abstains"
    return "names the labeled step" if pred == label_step else "names another step"


def vote_table(labels, outcomes):
    """Runs and recoveries by what the vote decided, for all runs and for each final category."""
    subsets = ["all"] + sorted({lab["category"] for lab in labels.values()})
    counts = {(s, v): [0, 0] for s in subsets for v in VOTE_ROWS}
    for r in outcomes:
        lab = labels[r["task_id"]]
        key = vote_key(r["decision"], lab["faulty_step"])
        for s in ("all", lab["category"]):
            counts[(s, key)][0] += 1
            counts[(s, key)][1] += bool(r["recovered"])
    return pd.DataFrame([{"subset": s, "vote": v, "runs": n, "recovered": rec}
                         for (s, v), (n, rec) in counts.items()], columns=ERROR_COLUMNS)


def tokens_per_recovery(per_task):
    rec = analyze.recovery_table(per_task)[["method", "n", "recovered"]]
    t = rec.merge(analyze.cost_table(per_task)[["method", "mean_tokens"]], on="method")
    t["tokens_per_recovery"] = (t.mean_tokens * t.n / t.recovered).where(t.recovered > 0).round(0)
    return t[TOKEN_COLUMNS]


def within(rows, n):
    """Task ids recovered within the first n attempts (rows as analyze._attempt_rows gives them)."""
    return {r["task_id"] for r in rows if r["attempt"] <= n and r["correct"]}


def combined(per_task, teacher_rows):
    """(AgentReplay cap 1 then teacher-restart +fmt attempt 1, teacher-restart +fmt within 2), as counts."""
    ours = set(per_task[(per_task.method == analyze.REFERENCE) & per_task.recovered.astype(bool)].task_id)
    return len(ours | within(teacher_rows, 1)), len(within(teacher_rows, 2))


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
    tables = os.path.join(args.root, "tables")
    os.makedirs(tables, exist_ok=True)

    t1 = vote_table(labels, outcomes)
    t1.to_csv(os.path.join(tables, f"error_analysis_{args.split}.csv"), index=False)
    print("AgentReplay cap 1: runs and recoveries by what the vote decided\n" + t1.to_string(index=False))

    print(f"\nLoading {args.split} results:")
    per_task = analyze.load_all(args.split, args.root)
    t2 = tokens_per_recovery(per_task)
    t2.to_csv(os.path.join(tables, f"tokens_per_recovery_{args.split}.csv"), index=False)
    print("\nTokens per recovered run\n" + t2.to_string(index=False))

    base = analyze.baselines_dir(args.split, args.root)
    if os.path.exists(os.path.join(base, "teacher_restart_format_check.jsonl")):
        both, twice = combined(per_task, analyze._attempt_rows(base, "teacher_restart", True))
        print(f"\nAgentReplay cap 1, then teacher-restart +fmt: {both}/{len(outcomes)} recovered; "
              f"teacher-restart +fmt within 2 attempts: {twice}/{len(outcomes)}")
    print(f"\nWrote {tables}/error_analysis_{args.split}.csv and tokens_per_recovery_{args.split}.csv")


if __name__ == "__main__":
    main()
