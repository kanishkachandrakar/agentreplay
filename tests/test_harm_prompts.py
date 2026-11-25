"""Harm mode's neutral wording, and proof that the frozen oracle prompts are unchanged.

Run from the repo root:  python -m pytest tests -q
"""
import importlib.util
import subprocess
import sys

import pytest

from agentreplay import diagnose as d
from tests.test_diagnose import DIAG_STEP1, ScriptedLLM, failed_trace, task  # noqa: F401  (fixture)

FROZEN_TAG = "prompts-v3-frozen"


@pytest.fixture(scope="module")
def frozen():
    """agentreplay/diagnose.py as it was at the freeze tag, imported as a module."""
    try:
        src = subprocess.run(["git", "show", f"{FROZEN_TAG}:agentreplay/diagnose.py"], check=True,
                             capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git tag {FROZEN_TAG} is not available")
    spec = importlib.util.spec_from_loader("agentreplay._frozen_diagnose", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "agentreplay"
    sys.modules[spec.name] = mod
    exec(compile(src, "diagnose@" + FROZEN_TAG, "exec"), mod.__dict__)
    return mod


def test_oracle_prompts_match_the_freeze_tag(frozen, task):
    trace = failed_trace(task)
    for prompt in ("forward", "backward"):
        assert d.diagnosis_messages(task, trace, prompt) == frozen.diagnosis_messages(task, trace, prompt)
    for diag in ({"faulty_step": 0, "category": "method", "reason": "r"},
                 {"faulty_step": 1, "category": "comprehension", "reason": "r"},
                 {"faulty_step": "FINAL", "category": "format", "reason": "r"}):
        assert d.repair_messages(task, trace, diag) == frozen.repair_messages(task, trace, diag)
    for name in ("SYSTEM_DIAGNOSE", "RULES", "ANSWER_SPEC", "PROMPT_FORWARD", "PROMPT_BACKWARD", "RETRY",
                 "SYSTEM_REPAIR", "REPAIR_CODE_PROMPT", "NAMESPACE_FIRST", "NAMESPACE_AFTER",
                 "REPAIR_FINAL_PROMPT", "RETRY_CODE", "RETRY_NOOP", "RETRY_FINAL", "RETRY_FINAL_FORMAT",
                 "CATEGORIES", "PROMPT_VERSION"):
        assert getattr(d, name) == getattr(frozen, name), name


def test_harm_prompts_never_say_the_run_failed(task):
    trace = failed_trace(task)
    diag = {"faulty_step": 1, "category": "comprehension", "reason": "r"}
    final = {"faulty_step": "FINAL", "category": "format", "reason": "r"}
    texts = [m["content"] for p in ("forward", "backward") for m in d.diagnosis_messages(task, trace, p, "harm")]
    texts += [m["content"] for x in (diag, final) for m in d.repair_messages(task, trace, x, "harm")]
    for text in texts:
        assert "failed" not in text and "marked incorrect" not in text and "which is wrong" not in text
    user = d.diagnosis_messages(task, trace, "forward", "harm")[1]["content"]
    assert user.rstrip().endswith(d.ANSWER_SPEC.format(last_step=len(trace["steps"]) - 1))
    assert d.NEUTRAL_LINE in user and "category correct" in user and "- correct:" in user


def test_harm_prompts_differ_only_in_the_swapped_sentences(task):
    # Undoing the swaps gives back the frozen prompt exactly.
    trace = failed_trace(task)
    oracle = d.diagnosis_messages(task, trace, "backward")[1]["content"]
    harm = d.diagnosis_messages(task, trace, "backward", "harm")[1]["content"]
    undo = [("Here is a run.", "Here is a failed run."), (d.NEUTRAL_LINE, d.ORACLE_LINE)]
    undo += [(new, old) for old, new in d._HARM_RULES]
    undo += [("Decide whether the run has a faulty step by working backwards. Start from the final answer:\n"
              "decide whether a value in it is wrong, and which",
              "Find the faulty step by working backwards. Start from the final answer, which is wrong: decide\n"
              "which value in it is wrong"),
             ('"FINAL". If no value is wrong and the final answer is right, answer "NONE" with category\n'
              'correct.\n\nHow to label:', '"FINAL".\n\nHow to label:')]
    for new, old in undo:
        harm = harm.replace(new, old)
    assert harm == oracle


def test_harm_diagnosis_accepts_none_correct_and_oracle_does_not(task):
    trace = failed_trace(task)
    reply = '{"faulty_step": "NONE", "category": "correct", "reason": "All steps are right."}'
    harm = d.diagnose(task, trace, ScriptedLLM([reply]), mode="harm")
    assert (harm["faulty_step"], harm["category"], harm["llm_calls"], harm["mode"]) == ("NONE", "correct", 1, "harm")
    oracle = d.diagnose(task, trace, ScriptedLLM([reply, reply]))
    assert oracle["faulty_step"] is None and oracle["llm_calls"] == 2 and oracle["mode"] == "oracle"


def test_note_is_appended_to_the_repair_prompt(task):
    trace = failed_trace(task)
    diag = {"faulty_step": 1, "category": "comprehension", "reason": "r"}
    plain = d.repair_messages(task, trace, diag)[1]["content"]
    noted = d.repair_messages(task, trace, diag, note="NOTE")[1]["content"]
    assert noted == plain + "\n\nNOTE"


def test_unknown_mode_is_refused(task):
    with pytest.raises(ValueError):
        d.diagnosis_messages(task, failed_trace(task), "forward", "lenient")
