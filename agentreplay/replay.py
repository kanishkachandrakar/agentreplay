"""Replay a failed run from a repaired step.

Given a recorded trace and a repair at step k:
  1. Start a fresh executor (clean environment, no leftover state from the failed run).
  2. Re-execute the unchanged prefix (steps 0..k-1) exactly as recorded.
  3. Execute the repaired code in place of step k.
  4. Let the worker continue from there until it answers or hits the step budget.

A repair can also target the final answer itself (for format-only failures); then no
code is re-run and no LLM call is made.

Gold answers are never used here. Scoring happens afterwards, outside this module.
"""
import copy
import os
import re
import time

from .agent import NUDGE, continue_agent, feedback_message, initial_messages
from .executor import Executor

# Recorded code contains absolute CSV paths from the machine that ran it (e.g. Colab's
# /content/...). Point them at this machine's copy of the DABench tables instead.
_TABLES_PATH_RE = re.compile(r"""[^'"\s]*?/da-dev-tables/""")


def localize_paths(code, task):
    if code is None:
        return None
    tables_dir = os.path.dirname(task["csv_path"]).replace("\\", "/") + "/"
    return _TABLES_PATH_RE.sub(lambda _: tables_dir, code)


def _assistant_turn(thought, code):
    """Rebuild the assistant message for a recorded step."""
    if code is None:
        return {"role": "assistant", "content": thought or ""}
    head = f"{thought}\n" if thought else ""
    return {"role": "assistant", "content": f"{head}```python\n{code}```"}


def rebuild_prefix(task, trace, k, timeout=60, on_step=None):
    """Re-run steps 0..k-1 in a fresh executor (on_step(step) after each, if given).

    Returns (executor, messages, steps, mismatches). `mismatches` lists prefix steps whose
    re-run output or error differs from the recording (e.g. randomness in the agent's code).
    """
    ex = Executor(timeout=timeout)
    messages = initial_messages(task)
    steps, mismatches = [], []
    for old in trace["steps"][:k]:
        messages.append(_assistant_turn(old["thought"], old["code"]))
        if old["code"] is None:
            steps.append(dict(old))
            if on_step:
                on_step(steps[-1])
            messages.append({"role": "user", "content": NUDGE})
            continue
        code = localize_paths(old["code"], task)
        result = ex.run(code)
        if result["output"] != old["output"] or result["error"] != old["error"]:
            mismatches.append(old["step"])
        steps.append({**old, "code": code, **result, "rerun": True})
        if on_step:
            on_step(steps[-1])
        messages.append(feedback_message(result))
    return ex, messages, steps, mismatches


def replay(task, trace, k, llm=None, repaired_code=None, repaired_answer=None,
           note="Revised step.", max_steps=8, min_steps_after=3, timeout=60, on_step=None):
    """Replay `trace` with step k repaired. Exactly one of repaired_code / repaired_answer.

    - repaired_code: new code for step k (0 <= k < len(steps)); the worker continues after it.
    - repaired_answer: a corrected final answer; k is ignored and nothing is re-run.

    The total step budget is max(max_steps, k + 1 + min_steps_after), so a repair late in the
    run still leaves the worker room to finish. Token counts cover new LLM calls only.
    on_step(step), if given, is called with each step's record as it runs: the re-run prefix,
    the repaired step, then the worker's new steps (the demo streams them). It changes nothing else.
    """
    if (repaired_code is None) == (repaired_answer is None):
        raise ValueError("Pass exactly one of repaired_code or repaired_answer.")

    t0 = time.time()
    new = copy.deepcopy(trace)
    new.update({"replay_of": trace["task_id"], "tokens": 0, "repair": {},
                "prefix_mismatches": [], "final_answer": None, "stop_reason": None})
    for key in ("correct", "per_answer", "predicted", "failure_type"):
        new.pop(key, None)

    if repaired_answer is not None:
        new["repair"] = {"kind": "final_answer", "answer": repaired_answer}
        new["final_answer"] = repaired_answer
        new["stop_reason"] = "answered"
        new["seconds"] = round(time.time() - t0, 1)
        return new

    if not 0 <= k < len(trace["steps"]):
        raise ValueError(f"Step {k} is out of range for a trace with {len(trace['steps'])} steps.")
    if llm is None:
        raise ValueError("A code repair needs an llm so the worker can continue.")

    ex, messages, steps, mismatches = rebuild_prefix(task, trace, k, timeout, on_step)

    # The repaired step, written as if the worker had produced it.
    messages.append(_assistant_turn(note, repaired_code))
    result = ex.run(repaired_code)
    steps.append({"step": k, "thought": note, "code": repaired_code, **result, "repaired": True})
    if on_step:
        on_step(steps[-1])
    messages.append(feedback_message(result))

    new.update({"steps": steps, "prefix_mismatches": mismatches,
                "repair": {"kind": "code", "step": k, "code": repaired_code,
                           "original_code": trace["steps"][k]["code"]}})
    budget = max(max_steps, k + 1 + min_steps_after)
    continue_agent(llm, messages, ex, new, start_step=k + 1, max_steps=budget, on_step=on_step)
    new["seconds"] = round(time.time() - t0, 1)
    return new
