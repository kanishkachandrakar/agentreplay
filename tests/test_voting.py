"""Tests for the majority vote over teacher diagnoses.

Run from the repo root:  python -m pytest tests -q
"""
import itertools

from agentreplay.voting import vote
from tests.test_graph import fake_vote


def test_two_of_three_agree_and_none_abstains():
    assert vote([{"faulty_step": 3}, {"faulty_step": 3}, {"faulty_step": "FINAL"}]) == {
        "decision": 3, "votes": [3, 3, "FINAL"], "n_agree": 2}
    assert vote([{"faulty_step": "NONE"}, {"faulty_step": "NONE"}, {"faulty_step": 2}]) == {
        "decision": None, "votes": [None, None, 2], "n_agree": 0}


def test_final_can_win_and_unanimous_counts_three():
    assert vote([{"faulty_step": "FINAL"}, {"faulty_step": 2}, {"faulty_step": "FINAL"}]) == {
        "decision": "FINAL", "votes": ["FINAL", 2, "FINAL"], "n_agree": 2}
    assert vote([{"faulty_step": 0}] * 3) == {"decision": 0, "votes": [0, 0, 0], "n_agree": 3}


def test_no_agreement_abstains():
    assert vote([{"faulty_step": 0}, {"faulty_step": 1}, {"faulty_step": "FINAL"}]) == {
        "decision": None, "votes": [0, 1, "FINAL"], "n_agree": 0}


def test_one_abstention_does_not_block_two_agreeing_votes():
    assert vote([{"faulty_step": "NONE"}, {"faulty_step": 2}, {"faulty_step": 2}])["decision"] == 2
    assert vote([None, {"faulty_step": 1}, {"faulty_step": 1}])["decision"] == 1  # a diagnoser that has not run


def test_invalid_diagnoses_abstain():
    cases = [None, {}, {"faulty_step": None}, {"faulty_step": -1}, {"faulty_step": True},
             {"faulty_step": 1.0}, {"faulty_step": "1"}, {"faulty_step": "final"}, "1", 1]
    for bad in cases:
        assert vote([bad, bad, {"faulty_step": 1}]) == {"decision": None, "votes": [None, None, 1], "n_agree": 0}, bad


def test_votes_keep_input_order():
    assert vote([{"faulty_step": 2}, {"faulty_step": "NONE"}, {"faulty_step": 2}])["votes"] == [2, None, 2]


def test_same_decisions_as_the_vote_the_graph_tests_use():
    """tests/test_graph.py runs the loop with fake_vote; the real vote must agree on valid inputs."""
    values = [0, 1, "FINAL", "NONE", None]
    for combo in itertools.product(values, repeat=3):
        diagnoses = [{"faulty_step": v} for v in combo]
        assert vote(diagnoses) == fake_vote(diagnoses), combo
