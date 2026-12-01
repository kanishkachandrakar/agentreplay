"""Majority vote over several teacher diagnoses of the same failed trace."""


def _ballot(diagnosis):
    """One diagnosis as a vote: a step number (int >= 0) or "FINAL"; None (abstain) for anything else.

    "NONE", None, a missing key, a non-dict diagnosis (a diagnoser that has not run), a negative
    step, a bool, a float or a digit string all abstain. diagnose.diagnose already returns ints
    and upper-case "FINAL"/"NONE", so nothing valid is lost by being strict here.
    """
    if not isinstance(diagnosis, dict):
        return None
    step = diagnosis.get("faulty_step")
    if isinstance(step, str) and step == "FINAL":
        return "FINAL"
    if type(step) is int and step >= 0:  # type() rather than isinstance(): True is not step 1
        return step
    return None


def vote(diagnoses: list[dict]) -> dict:
    """Combine 3 diagnoses (as returned by diagnose.diagnose) into one decision.

    Each diagnosis is a dict with a "faulty_step" key that is a step number (int),
    "FINAL", "NONE" or None.

    Rules:
      - 2 of 3 must agree on faulty_step for a decision.
      - "NONE", None and anything invalid (missing key, a bad type, a negative step)
        count as abstain votes. Abstain votes never form a majority, so two "NONE"
        votes do not give a decision.
      - With no 2-of-3 agreement, decision is None (abstain).

    Returns:
      {"decision": int | "FINAL" | None,  # the agreed faulty_step, or None = abstain
       "votes": [...],                     # one per diagnosis, in input order: int, "FINAL" or None (abstain)
       "n_agree": int}                     # how many votes match the decision (0 when decision is None)

    Example:
      vote([{"faulty_step": 3}, {"faulty_step": 3}, {"faulty_step": "FINAL"}])
      -> {"decision": 3, "votes": [3, 3, "FINAL"], "n_agree": 2}
    """
    votes = [_ballot(d) for d in diagnoses]
    counts = {}
    for v in votes:
        if v is not None:
            counts[v] = counts.get(v, 0) + 1
    # With 3 diagnoses at most one value can reach 2 votes. With more, the decision is the value
    # with the most votes (at least 2), and a tie for the most votes abstains.
    top = max(counts.values(), default=0)
    leaders = [v for v, n in counts.items() if n == top]
    if top >= 2 and len(leaders) == 1:
        return {"decision": leaders[0], "votes": votes, "n_agree": top}
    return {"decision": None, "votes": votes, "n_agree": 0}
