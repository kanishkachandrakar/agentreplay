"""Tests for the majority vote over teacher diagnoses.

Run from the repo root:  python -m pytest tests -q
"""
import pytest

from agentreplay.voting import vote


@pytest.mark.skip(reason="voting.vote is a stub; remove this skip once it is implemented")
def test_two_of_three_agree_and_none_abstains():
    assert vote([{"faulty_step": 3}, {"faulty_step": 3}, {"faulty_step": "FINAL"}]) == {
        "decision": 3, "votes": [3, 3, "FINAL"], "n_agree": 2}
    assert vote([{"faulty_step": "NONE"}, {"faulty_step": "NONE"}, {"faulty_step": 2}]) == {
        "decision": None, "votes": [None, None, 2], "n_agree": 0}
