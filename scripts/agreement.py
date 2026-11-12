"""Inter-annotator agreement for the faulty-step labels (see docs/labeling_guide.md).

Usage (from the repo root):
    python -m scripts.agreement labels/labels_KC.csv labels/labels_SR.csv

Prints exact agreement and Cohen's kappa for `faulty_step` and `category` on the traces both
people labeled, and writes the disagreements next to the first file for adjudication.
"""
import argparse
import csv
import os

from sklearn.metrics import cohen_kappa_score

CATEGORIES = ("comprehension", "data_handling", "method", "code_error", "format", "budget",
              "benchmark_issue")
FIELDS = ("faulty_step", "category")


def normalize_step(value):
    v = value.strip().upper()
    if v in ("FINAL", "NONE"):
        return v
    if v.isdigit():
        return str(int(v))
    raise ValueError(f"faulty_step must be a step number, FINAL or NONE, not {value!r}")


def read_labels(path):
    """Return {task_id: row}, validating each row against the guide."""
    out = {}
    with open(path, newline="") as f:
        for n, row in enumerate(csv.DictReader(f), start=2):
            where = f"{path}, line {n}"
            if not row.get("task_id", "").strip():
                continue
            tid = int(row["task_id"])
            if tid in out:
                raise ValueError(f"{where}: task {tid} is labeled twice")
            try:
                row["faulty_step"] = normalize_step(row["faulty_step"])
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None
            row["category"] = row["category"].strip().lower()
            if row["category"] not in CATEGORIES:
                raise ValueError(f"{where}: unknown category {row['category']!r}; use one of {CATEGORIES}")
            step, cat = row["faulty_step"], row["category"]
            if (step == "FINAL") != (cat == "format"):
                raise ValueError(f"{where}: FINAL goes with category 'format', and only with it")
            if (step == "NONE") != (cat in ("budget", "benchmark_issue")):
                raise ValueError(f"{where}: NONE goes with 'budget' or 'benchmark_issue', and only with them")
            out[tid] = row
    return out


def agreement(a, b):
    common = sorted(set(a) & set(b))
    result = {"n_common": len(common), "only_first": sorted(set(a) - set(b)),
              "only_second": sorted(set(b) - set(a))}
    for field in FIELDS:
        x, y = [a[t][field] for t in common], [b[t][field] for t in common]
        exact = sum(p == q for p, q in zip(x, y)) / len(common) if common else None
        kappa = None  # undefined when nothing is shared, or only one label is ever used
        if common and len(set(x) | set(y)) > 1:
            kappa = round(float(cohen_kappa_score(x, y)), 3)
        result[field] = {"exact": round(exact, 3) if exact is not None else None, "kappa": kappa}
    result["disagreements"] = [
        {"task_id": t, **{f"{f}_{s}": src[t][f] for f in FIELDS for s, src in (("1", a), ("2", b))}}
        for t in common if any(a[t][f] != b[t][f] for f in FIELDS)]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first")
    ap.add_argument("second")
    args = ap.parse_args()
    res = agreement(read_labels(args.first), read_labels(args.second))
    print(f"Traces labeled by both: {res['n_common']}")
    if res["only_first"] or res["only_second"]:
        print(f"Only in {args.first}: {res['only_first']}; only in {args.second}: {res['only_second']}")
    for field in FIELDS:
        kappa = res[field]["kappa"]
        print(f"{field:<12} exact agreement {res[field]['exact']}, Cohen's kappa "
              f"{kappa if kappa is not None else 'undefined (one label only)'}")
    out = os.path.join(os.path.dirname(args.first) or ".", "disagreements.csv")
    cols = ["task_id"] + [f"{f}_{s}" for f in FIELDS for s in ("1", "2")]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(res["disagreements"])
    print(f"{len(res['disagreements'])} disagreements written to {out}")


if __name__ == "__main__":
    main()
