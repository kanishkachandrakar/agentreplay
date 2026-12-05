"""Build labels/final.csv from the two labelers' sheets and the adjudication sheet.

Usage (from the repo root):
    python -m scripts.finalize_labels labels/labels_KC_heldout.csv labels/labels_SR_heldout.csv \
        labels/adjudication.csv

A task both labelers agree on (same faulty step and category) keeps that label. Every
disagreement takes `proposed_final` ("<step>/<category>", e.g. "3/data_handling") from the
adjudication sheet, which must cover exactly the disagreements. The output has the guide's
columns with labeler = final (docs/labeling_guide.md), one row per task, and is checked with
the same rules as the sheets (scripts/agreement.read_labels).

  confidence        sure if both labelers were sure, else unsure; adjudicated rows are unsure
  ambiguous_reason  the labelers' reasons, or "disagreement, adjudicated"
  notes             both labelers' notes, or the adjudication reason
"""
import argparse
import csv
import os

from scripts.agreement import FIELDS, agreement, normalize_step, read_labels

COLUMNS = ["task_id", "labeler", "faulty_step", "category", "confidence", "ambiguous_reason", "notes", "minutes"]


def parse_label(text):
    """'3/data_handling' or '3 / data_handling (unsure)' -> ('3', 'data_handling')."""
    step, _, category = text.split("(")[0].partition("/")
    if not category.strip():
        raise ValueError(f"expected '<step>/<category>', not {text!r}")
    return normalize_step(step), category.strip().lower()


def read_adjudication(path):
    with open(path, newline="") as f:
        return {int(r["task_id"]): r for r in csv.DictReader(f) if r.get("task_id", "").strip()}


def joined(pairs):
    return "; ".join(f"{who}: {text.strip()}" for who, text in pairs if text and text.strip())


def finalize(first, second, adjudication):
    """Rows of the final sheet (sorted by task) from two read_labels() sheets and the adjudication rows."""
    if set(first) != set(second):
        raise ValueError(f"the sheets label different tasks: only in the first {sorted(set(first) - set(second))}, "
                         f"only in the second {sorted(set(second) - set(first))}")
    disagreements = {t for t in first if any(first[t][f] != second[t][f] for f in FIELDS)}
    if set(adjudication) != disagreements:
        raise ValueError(f"the adjudication sheet must cover exactly the {len(disagreements)} disagreements: "
                         f"missing {sorted(disagreements - set(adjudication))}, "
                         f"not a disagreement {sorted(set(adjudication) - disagreements)}")
    rows = []
    for t in sorted(first):
        a, b = first[t], second[t]
        who = (a["labeler"].strip() or "first", b["labeler"].strip() or "second")
        if t in disagreements:
            adj = adjudication[t]
            for name, row in zip(who, (a, b)):  # the adjudication sheet's copy of each label must match the sheet
                col = f"{name}_label"
                if adj.get(col, "").strip() and parse_label(adj[col]) != (row["faulty_step"], row["category"]):
                    raise ValueError(f"task {t}: {col} {adj[col]!r} does not match {name}'s sheet "
                                     f"({row['faulty_step']}/{row['category']})")
            step, category = parse_label(adj["proposed_final"])
            rows.append({"task_id": t, "labeler": "final", "faulty_step": step, "category": category,
                         "confidence": "unsure", "ambiguous_reason": "disagreement, adjudicated",
                         "notes": f"adjudicated: {adj.get('reason', '').strip()}", "minutes": ""})
        else:
            sure = all(r["confidence"].strip().lower() == "sure" for r in (a, b))
            rows.append({"task_id": t, "labeler": "final", "faulty_step": a["faulty_step"],
                         "category": a["category"], "confidence": "sure" if sure else "unsure",
                         "ambiguous_reason": joined(zip(who, (a["ambiguous_reason"], b["ambiguous_reason"]))),
                         "notes": "agreed" + (f"; {n}" if (n := joined(zip(who, (a["notes"], b["notes"])))) else ""),
                         "minutes": ""})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("first", help="one labeler's sheet, e.g. labels/labels_KC_heldout.csv")
    ap.add_argument("second", help="the other labeler's sheet, e.g. labels/labels_SR_heldout.csv")
    ap.add_argument("adjudication", help="task_id, proposed_final (and reason) for every disagreement")
    ap.add_argument("--out", default=os.path.join("labels", "final.csv"))
    args = ap.parse_args(argv)
    first, second = read_labels(args.first), read_labels(args.second)
    res = agreement(first, second)
    print(f"Traces labeled by both: {res['n_common']}")
    for field in FIELDS:
        print(f"{field:<12} exact agreement {res[field]['exact']}, Cohen's kappa {res[field]['kappa']}")
    rows = finalize(first, second, read_adjudication(args.adjudication))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    final = read_labels(args.out)  # the guide's rules (FINAL <-> format, NONE <-> budget/benchmark_issue)
    n_adj = sum(r["confidence"] == "unsure" and r["ambiguous_reason"] == "disagreement, adjudicated" for r in rows)
    print(f"Wrote {args.out}: {len(final)} rows OK ({len(rows) - n_adj} agreed, {n_adj} adjudicated)")


if __name__ == "__main__":
    main()
