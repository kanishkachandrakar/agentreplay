"""Closed-form scoring, matching the official DABench rule (eval_closed_form.py)."""
import re

ANSWER_RE = re.compile(r"@(\w+)\[(.*?)\]")


def extract(text):
    return dict(ANSWER_RE.findall(text or ""))


def is_equal(pred, gold):
    if pred is None:
        return False
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except (TypeError, ValueError):
        return False


def score(final_answer, gold):
    """Return (all_correct, per-answer correctness dict, extracted predictions)."""
    pred = extract(final_answer)
    per = {k: is_equal(pred.get(k), v) for k, v in gold.items()}
    return all(per.values()), per, pred
