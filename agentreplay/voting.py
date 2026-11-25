"""Majority vote over several teacher diagnoses of the same failed trace.

Stub: interface only, implementation to follow.
"""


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
    # TODO: implement the 2-of-3 vote described above.
    raise NotImplementedError("voting.vote is not implemented yet")
