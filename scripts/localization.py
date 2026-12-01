"""Score diagnosers against a hand-labeled key: how often they find the faulty step (RQ2).

Usage (from the repo root):
    python -m scripts.localization labels/dev_key.csv results/repair/qwen3-8b_20261106-0703/*/

Each folder holds one diagnoser's diagnoses.jsonl. Prints, per diagnoser, for the majority
(a faulty_step named by at least 2 diagnosers) and for voting.vote() (the repair loop's vote, where
NONE abstains; give the folders in the loop's order): exact faulty_step accuracy, category accuracy,
accuracy on tasks labeled FINAL (format-only failures), how many step-0 predictions were right,
and a predicted-vs-labeled confusion table.
Key rows with no faulty_step yet are skipped and counted, so a half-filled key still works.
"""
import argparse
import collections
import csv
import json
import os

from agentreplay.voting import vote
from scripts.agreement import CATEGORIES, normalize_step

ABSTAIN, NO_MAJORITY, MISSING = "abstain", "no_majority", "missing"


def read_key(path):
    """Return ({task_id: {"faulty_step", "category"}}, number of rows skipped as unlabeled)."""
    key, skipped = {}, 0
    with open(path, newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            if not row.get("task_id", "").strip():
                continue
            if not (row.get("faulty_step") or "").strip():
                skipped += 1
                continue
            try:
                step = normalize_step(row["faulty_step"])
            except ValueError as e:
                raise ValueError(f"{path}, line {n}: {e}") from None
            cat = (row.get("category") or "").strip().lower() or None
            if cat is not None and cat not in CATEGORIES:
                raise ValueError(f"{path}, line {n}: unknown category {cat!r}; use one of {CATEGORIES}")
            key[int(row["task_id"])] = {"faulty_step": step, "category": cat}
    return key, skipped


def _step(value):
    return ABSTAIN if value is None else str(value)


def read_diagnoses(folder):
    """{task_id: {"faulty_step", "category"}} from the latest finished row per task."""
    out = {}
    with open(os.path.join(folder, "diagnoses.jsonl")) as f:
        for r in map(json.loads, f):
            if r.get("harness_error") is None:
                out[r["task_id"]] = {"faulty_step": _step(r["faulty_step"]), "category": r["category"]}
    return out


def majority(diagnosers):
    """Per task, the faulty_step named by at least 2 diagnosers (abstentions don't vote).

    The category is the most common one among the diagnosers that named that step; on a tie,
    the first in the order given.
    """
    out = {}
    for tid in set().union(*diagnosers):
        votes = [d[tid] for d in diagnosers if tid in d and d[tid]["faulty_step"] != ABSTAIN]
        counts = collections.Counter(v["faulty_step"] for v in votes)
        top = counts.most_common(1)
        if not top or top[0][1] < 2:
            out[tid] = {"faulty_step": NO_MAJORITY, "category": None}
            continue
        step = top[0][0]
        cats = [v["category"] for v in votes if v["faulty_step"] == step]
        out[tid] = {"faulty_step": step, "category": max(cats, key=cats.count)}
    return out


def _vote_input(pred):
    """A localization prediction back in diagnose()'s form for vote(): step int, "FINAL", "NONE" or None."""
    step = pred["faulty_step"]
    return {"faulty_step": None if step == ABSTAIN else int(step) if step.isdigit() else step}


def voted(diagnosers):
    """Per task, voting.vote() over the diagnosers in the order given, as the repair loop votes.

    Unlike majority(), NONE abstains, so two NONE votes give no decision. The category is that
    of the first diagnoser (in the order given) that named the decided step, as the loop's repair
    target is.
    """
    out = {}
    for tid in set().union(*diagnosers):
        v = vote([_vote_input(d[tid]) if tid in d else None for d in diagnosers])
        if v["decision"] is None:
            out[tid] = {"faulty_step": NO_MAJORITY, "category": None}
            continue
        step = str(v["decision"])
        out[tid] = {"faulty_step": step,
                    "category": next(d[tid]["category"] for d in diagnosers if tid in d and d[tid]["faulty_step"] == step)}
    return out


def score(key, preds):
    """Accuracy of `preds` on the labeled tasks. A task with no diagnosis counts as wrong."""
    pairs = [(preds.get(t, {"faulty_step": MISSING, "category": None}), lab) for t, lab in key.items()]
    with_cat = [(p, lab) for p, lab in pairs if lab["category"] is not None]
    final = [p["faulty_step"] == "FINAL" for p, lab in pairs if lab["faulty_step"] == "FINAL"]
    step0 = [lab["faulty_step"] == "0" for p, lab in pairs if p["faulty_step"] == "0"]
    return {
        "n": len(pairs),
        "step_correct": sum(p["faulty_step"] == lab["faulty_step"] for p, lab in pairs),
        "category_n": len(with_cat),
        "category_correct": sum(p["category"] == lab["category"] for p, lab in with_cat),
        "final_labeled": len(final),
        "final_correct": sum(final),
        "step0_predicted": len(step0),
        "step0_correct": sum(step0),
        "confusion": collections.Counter((p["faulty_step"], lab["faulty_step"]) for p, lab in pairs),
    }


def _order(label):
    return (0, int(label), "") if label.isdigit() else (1, 0, label)


def _frac(a, b):
    return f"{a}/{b} ({a / b:.0%})" if b else "n/a"


def report(name, s):
    lines = [f"\n== {name} ==",
             f"faulty_step accuracy:    {_frac(s['step_correct'], s['n'])}",
             f"category accuracy:       {_frac(s['category_correct'], s['category_n'])}",
             f"FINAL labels found:      {_frac(s['final_correct'], s['final_labeled'])}",
             f"step-0 predictions right: {_frac(s['step0_correct'], s['step0_predicted'])}",
             "confusion (rows: predicted, columns: labeled):"]
    preds = sorted({p for p, _ in s["confusion"]}, key=_order)
    labels = sorted({lab for _, lab in s["confusion"]}, key=_order)
    width = max([len(x) for x in preds + labels] + [5])
    lines.append(" " * (width + 2) + " ".join(f"{lab:>{width}}" for lab in labels))
    for p in preds:
        lines.append(f"{p:>{width}}  " + " ".join(f"{s['confusion'][(p, lab)] or '.':>{width}}" for lab in labels))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key", help="labels/dev_key.csv or another sheet in the label format")
    ap.add_argument("folders", nargs="+", help="diagnoser folders with diagnoses.jsonl")
    args = ap.parse_args()
    key, skipped = read_key(args.key)
    print(f"{len(key)} labeled tasks; {skipped} rows skipped (no faulty_step yet)")
    if not key:
        return
    diagnosers = []
    for folder in args.folders:
        preds = read_diagnoses(folder)
        diagnosers.append(preds)
        print(report(os.path.basename(folder.rstrip("/")), score(key, preds)))
    if len(diagnosers) >= 2:
        print(report(f"majority (at least 2 of {len(diagnosers)})", score(key, majority(diagnosers))))
        print(report("voting.vote() (repair loop; NONE abstains)", score(key, voted(diagnosers))))


if __name__ == "__main__":
    main()
