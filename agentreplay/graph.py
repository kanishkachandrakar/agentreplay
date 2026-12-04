"""The repair loop as a LangGraph StateGraph: diagnose -> vote -> repair -> replay -> check.

    diagnose  three diagnosers (14B forward, 14B backward, 8B forward) each name a faulty step
    vote      voting.vote(): 2 of 3 must agree on faulty_step, else abstain
    repair    the teacher rewrites the voted step (or the final answer)
    replay    the frozen 8B worker replays from the repaired step at temperature 0
    check     deterministic only: the answer-format check and (oracle mode) the scorer

    vote  --abstain-->  END
    check --recovered / answered / cap reached-->  END
    check --attempt < cap, or a format fix is due-->  repair

Attempt 1 is the current single-attempt repair, unchanged: the teacher at temperature 0 and
scripts/run_repair.py's repair step, including the v3 format-check routing (a format-only
failure goes to the FINAL repair whatever the vote says). Attempts 2+ re-repair the same voted
step with the teacher sampled at temperature 0.7 (seed = attempt number), and the prompt gets a
note on the previous attempt: its repair, the replay's final answer and its last error.
Within an attempt, a code repair whose replayed answer fails the format check gets one FINAL
(format) repair, as in run_repair's phase 4; it does not use up an attempt.
format_check=False (oracle mode only; the ablation, like run_repair's --no_format_check) turns
the answer-format check off: no routing of format-only failures to the FINAL repair, no format
retry inside a FINAL repair, and no format fix after a replay. The scorer still decides recovery.

Modes:
  oracle  only scorer-marked failures; the frozen prompts ("marked incorrect"). The scorer is the
          check: a correct replay ends the loop as recovered.
  harm    every trace, correct and failed; neutral wording ("this run's answer has not been
          checked") and diagnosers may answer NONE. A repair runs only if the vote names a step
          or FINAL. The scorer is never used inside the loop, so the check is the format check
          alone: a well-formed answer ends the loop, a missing or malformed one is retried up to
          the cap. harm_effect() scores afterwards (wrong->right fixes, right->wrong breaks).
Gold answers are never shown to a model in either mode.

The graph is the control flow, used by the demo and the tests. For evaluation on a T4,
scripts/run_graph.py calls the same node functions phase by phase across tasks (all
diagnoses, all votes, then all repairs, all replays, all checks per attempt), so Ollama does
not swap models per task. Both follow SUCCESSOR and ROUTERS below.
"""
import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import voting
from .agent import OllamaLLM
from .baselines import MAX_NOTE_ANSWER, RETRY_SAMPLING, CountingLLM
from .checks import format_route
from .diagnose import HARM_PROMPT_VERSION, MODES, PROMPT_VERSION, _clip, diagnose, final_diagnosis, repair, replay_kwargs
from .replay import replay
from .scoring import score

TEACHER_CTX = 16384
NOTE_ERROR_CHARS = 400


# ---- models ------------------------------------------------------------------------------------

@dataclass
class Models:
    """Everything the nodes call. Tests pass fakes for every field."""
    diagnosers: list                  # [(llm, prompt)] in vote order
    teacher: Callable[[int], Any]     # attempt number -> the teacher LLM for that attempt
    worker: Any                       # the frozen worker, temperature 0
    vote: Callable = field(default=voting.vote)
    max_steps: int = 8
    on_step: Optional[Callable] = None  # replay() calls it with each replayed step (the demo); no effect on results


def teacher_llm(model, attempt, host="http://localhost:11434", num_ctx=TEACHER_CTX):
    """Attempt 1: temperature 0, seed 0 (as in run_repair). Attempts 2+: the baselines' retry
    sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0) with seed = attempt number."""
    if attempt == 1:
        return OllamaLLM(model=model, host=host, num_ctx=num_ctx)
    llm = OllamaLLM(model=model, host=host, temperature=RETRY_SAMPLING["temperature"], num_ctx=num_ctx,
                    seed=attempt)
    llm.options.update({k: v for k, v in RETRY_SAMPLING.items() if k != "temperature"})
    return llm


# ---- state -------------------------------------------------------------------------------------

class LoopState(TypedDict, total=False):
    task: dict
    trace: dict                # the original run
    mode: str                  # "oracle" or "harm"
    attempt_cap: int
    diagnoses: list            # one per diagnoser (None until it has run)
    vote: dict                 # vote()'s result
    target: Optional[dict]     # the voted diagnosis handed to repair (None if the vote abstained)
    route: dict                # checks.format_route() on the original answer
    attempt: int               # current attempt number (0 if the loop never repairs)
    format_fix_pending: bool   # this attempt's code replay failed the format check
    current: Optional[dict]    # the attempt in progress
    replayed: Optional[dict]   # the attempt's latest replayed trace
    attempts: list             # finished attempts, in order
    format_check: bool         # the answer-format check is on (False: the ablation); missing = on
    status: str                # running, abstained, recovered, answered or cap_reached


def initial_state(task, trace, mode="oracle", attempt_cap=1, n_diagnosers=3, format_check=True):
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}.")
    if mode == "harm" and not format_check:
        raise ValueError("Harm mode's check is the format check; format_check=False is for oracle mode only.")
    if attempt_cap < 1:
        raise ValueError("attempt_cap must be at least 1.")
    if mode == "oracle" and trace.get("correct"):
        raise ValueError(f"Task {task['id']} was answered correctly; oracle mode is for failed runs only.")
    return {"task": task, "trace": trace, "mode": mode, "attempt_cap": attempt_cap,
            "diagnoses": [None] * n_diagnosers, "vote": None, "target": None, "route": None,
            "attempt": 0, "format_fix_pending": False, "current": None, "replayed": None,
            "attempts": [], "format_check": format_check, "status": "running"}


def _format_check_on(state):
    return state.get("format_check", True)  # states saved before the flag existed had it on


# ---- nodes: each takes (state, models) and returns the keys it changes -------------------------

def diagnose_one(state, i, models):
    """Diagnoser i on this task (the batch runner calls this one diagnoser at a time)."""
    llm, prompt = models.diagnosers[i]
    t0 = time.time()
    d = diagnose(state["task"], state["trace"], llm, prompt, mode=state["mode"])
    diagnoses = list(state["diagnoses"])
    diagnoses[i] = {**d, "seconds": _since(t0)}
    return {"diagnoses": diagnoses}


def diagnose_node(state, models):
    state = dict(state)
    for i in range(len(models.diagnosers)):
        state.update(diagnose_one(state, i, models))
    return {"diagnoses": state["diagnoses"]}


def vote_node(state, models):
    """Vote, pick the diagnosis to repair, and decide whether the loop repairs at all.

    The repair prompt needs a category and reason, so the target is the first diagnosis (in
    diagnoser order) whose faulty_step is the decision. Oracle mode also repairs when the vote
    abstains but the answer is a format-only failure, as the current repair does; harm mode
    repairs only if the vote names a step or FINAL.
    """
    task, trace, diags = state["task"], state["trace"], state["diagnoses"]
    v = models.vote(diags)
    decision = v["decision"]
    target = None
    if decision is not None:
        match = next((d for d in diags if d and d.get("faulty_step") == decision), {})
        target = {"faulty_step": decision, "category": match.get("category"), "reason": match.get("reason")}
    route = (format_route(task, trace, trace["final_answer"]) if _format_check_on(state)
             else {"route": "diagnosis", "reason": "format_check_off", "problems": []})
    repairs = decision is not None or (state["mode"] == "oracle" and route["route"] == "format_check")
    return {"vote": v, "target": target, "route": route, "attempt": 1 if repairs else 0,
            "status": "running" if repairs else "abstained"}


def _since(t0):
    """Wall-clock seconds since t0. A node's first call after Ollama swaps models includes the load."""
    return round(time.time() - t0, 1)


def previous_attempt_note(record, mode):
    """What attempt n+1's teacher is told about attempt n (None if attempt n replayed nothing)."""
    if record.get("replay") is None:
        return None
    if mode == "oracle":
        parts = ["A previous repair was tried, and the run that followed it was marked incorrect."]
    else:
        parts = ["A previous repair was tried, and the run that followed it did not end with an answer "
                 "in the required format."]
    fix = record["fix"]
    if fix["kind"] == "code":
        parts.append(f"The previous repair of step {fix['step']}:\n```python\n{fix['repaired_code'].rstrip()}\n```")
    else:
        parts.append(f"The previous repaired answer:\nFINAL ANSWER: {fix['repaired_answer']}")
    answer = record.get("final_answer")
    if answer is None:
        parts.append("After it, the run used all its steps without a final answer.")
    else:
        answer = answer if len(answer) <= MAX_NOTE_ANSWER else answer[:MAX_NOTE_ANSWER] + " ...[truncated]"
        parts.append(f"After it, the run's final answer was:\n{answer}")
    if mode == "harm" and record.get("format_problems"):
        parts.append("That answer does not follow the required format: " + "; ".join(record["format_problems"]) + ".")
    if record.get("last_error"):
        parts.append(f"The run's last step ended with this error:\n{_clip(record['last_error'], NOTE_ERROR_CHARS)}")
    parts.append("Write a different repair. Do not repeat the previous one.")
    return "\n\n".join(parts)


def repair_node(state, models):
    from scripts.run_repair import repair_step  # scripts imports agentreplay, so import it late
    task, trace, mode, n = state["task"], state["trace"], state["mode"], state["attempt"]
    fc = _format_check_on(state)
    teacher = models.teacher(n)
    t0 = time.time()
    if state["format_fix_pending"]:
        cur = copy.deepcopy(state["current"])
        fix = repair(task, state["replayed"], final_diagnosis(cur["format_problems_after"]),
                     teacher, check_format=True, mode=mode)
        cur["format_fix"] = {**fix, "seconds": _since(t0)}
        return {"current": cur}
    if n == 1:
        row = repair_step({task["id"]: trace}, teacher, {task["id"]: state["target"]}, fc, mode)(task)
        route, fix, note = row["route"], row["fix"], None
    else:
        target = state["target"] or final_diagnosis(state["route"]["problems"])
        route = "diagnosis" if state["target"] else "format_check"
        note = previous_attempt_note(state["attempts"][-1], mode)
        fix = repair(task, trace, target, teacher, check_format=fc, mode=mode, note=note)
    fix = {**fix, "seconds": _since(t0)}
    return {"current": {"attempt": n, "route": route, "fix": fix, "note": note}, "replayed": None}


def _replay_info(new, counter, code_repair, seconds):
    """tool_calls: code steps this replay executed (the re-run prefix, the repaired step and the
    worker's new steps), as the baselines count a fresh run's. A final-answer repair runs nothing."""
    tool_calls = sum(s.get("code") is not None for s in new["steps"]) if code_repair else 0
    return {"final_answer": new["final_answer"], "stop_reason": new["stop_reason"], "steps": len(new["steps"]),
            "prefix_mismatches": new.get("prefix_mismatches", []),
            "tokens": counter.prompt_tokens + counter.completion_tokens, "llm_calls": counter.calls,
            "tool_calls": tool_calls, "seconds": seconds}


def replay_node(state, models):
    task, pending = state["task"], state["format_fix_pending"]
    cur = copy.deepcopy(state["current"])
    fix = cur["format_fix"] if pending else cur["fix"]
    key = "format_replay" if pending else "replay"
    if fix["kind"] == "abstain":
        cur[key] = None
        return {"current": cur, "replayed": state["replayed"] if pending else None}
    base = state["replayed"] if pending else state["trace"]
    counter = CountingLLM(models.worker)
    t0 = time.time()
    new = replay(task, base, fix.get("step"), counter, max_steps=models.max_steps, on_step=models.on_step,
                 **replay_kwargs(fix))
    cur[key] = _replay_info(new, counter, fix["kind"] == "code", _since(t0))
    return {"current": cur, "replayed": new}


def check_node(state, models):
    """Deterministic: the format check, and in oracle mode the scorer. No model calls."""
    from scripts.run_repair import _format_problems, _scored, needs_format_fix
    task, mode, n, pending = state["task"], state["mode"], state["attempt"], state["format_fix_pending"]
    cur, new = copy.deepcopy(state["current"]), state["replayed"]

    if not pending and new is not None:
        cur["format_problems_after"] = _format_problems(new["final_answer"], task)
        if _format_check_on(state) and needs_format_fix({"repair_kind": cur["fix"]["kind"], "format_problems_after": cur["format_problems_after"]}):
            return {"current": cur, "format_fix_pending": True, "status": "running"}

    # The attempt is over. A format fix that abstained keeps the code replay's answer but, as in
    # run_repair, does not count as recovered.
    fmt_abstained = pending and cur["format_fix"]["kind"] == "abstain"
    cur["final_answer"] = new["final_answer"] if new is not None else None
    cur["last_error"] = (new["steps"][-1].get("error") if new and new["steps"] else None)
    cur["format_problems"] = _format_problems(cur["final_answer"], task)
    cur["bucket"] = ("abstain" if cur["fix"]["kind"] == "abstain" else
                     "final_answer" if pending or cur["fix"]["kind"] == "final_answer" else "code")
    cur["trace"] = new
    if mode == "oracle":
        if new is None:
            correct, ftype = False, "abstained"
        else:
            correct, ftype = _scored(task, dict(new), {})
            correct = bool(correct) and not fmt_abstained
        cur.update(correct=correct, failure_type=ftype)
        done = "recovered" if correct else None
    else:
        done = "answered" if cur["final_answer"] is not None and not cur["format_problems"] else None
    status = done or ("running" if n < state["attempt_cap"] else "cap_reached")
    return {"current": None, "replayed": None, "format_fix_pending": False, "attempts": state["attempts"] + [cur],
            "attempt": n + 1 if status == "running" else n, "status": status}


NODES = {"diagnose": diagnose_node, "vote": vote_node, "repair": repair_node, "replay": replay_node,
         "check": check_node}


# ---- control flow: the one definition both the graph and the batch runner use ------------------

def after_vote(state):
    return END if state["status"] == "abstained" else "repair"


def after_check(state):
    return "repair" if state["status"] == "running" else END


SUCCESSOR = {"diagnose": "vote", "repair": "replay", "replay": "check"}
ROUTERS = {"vote": after_vote, "check": after_check}


def next_node(node, state):
    return SUCCESSOR[node] if node in SUCCESSOR else ROUTERS[node](state)


def recursion_limit(attempt_cap):
    """diagnose + vote, then per attempt at most repair, replay, check twice (with a format fix)."""
    return 2 + 6 * attempt_cap + 1


def build_graph(models):
    g = StateGraph(LoopState)
    for name, fn in NODES.items():
        g.add_node(name, lambda state, fn=fn: fn(state, models))
    g.add_edge(START, "diagnose")
    for node, succ in SUCCESSOR.items():
        g.add_edge(node, succ)
    g.add_conditional_edges("vote", after_vote, {"repair": "repair", END: END})
    g.add_conditional_edges("check", after_check, {"repair": "repair", END: END})
    return g.compile()


def run_task(task, trace, models, mode="oracle", attempt_cap=1, graph=None, format_check=True):
    """Run the whole loop on one task and return its final state."""
    graph = graph or build_graph(models)
    state = initial_state(task, trace, mode, attempt_cap, len(models.diagnosers), format_check)
    return graph.invoke(state, config={"recursion_limit": recursion_limit(attempt_cap)})


# ---- results -----------------------------------------------------------------------------------

def final_answer(state):
    """The loop's answer: the last attempt's (if it replayed anything), else the original run's."""
    for a in reversed(state.get("attempts") or []):
        if a.get("trace") is not None:
            return a["final_answer"]
    return state["trace"]["final_answer"]


def harm_effect(task, state):
    """Score before and after (gold used here only, after the loop): fixed, broken or unchanged."""
    before = bool(score(state["trace"]["final_answer"], task["gold"])[0])
    after = bool(score(final_answer(state), task["gold"])[0])
    effect = "fixed" if after and not before else "broken" if before and not after else "unchanged"
    return {"correct_before": before, "correct_after": after, "effect": effect}


def _cost(diags, attempts):
    """Per-task tokens, LLM calls and wall-clock seconds by phase, and the worker's tool calls.

    seconds is the sum of the model-calling nodes' times (the check node makes no model calls).
    It is None where a record has no time (states saved before seconds were recorded).
    """
    tokens = {"diagnosis": 0, "repair": 0, "replay": 0}
    calls = dict(tokens)
    seconds = {k: 0.0 for k in tokens}
    tool_calls = 0

    def add(phase, rec, n_tokens):
        tokens[phase] += n_tokens
        calls[phase] += rec.get("llm_calls", 0)
        secs = rec.get("seconds")
        seconds[phase] = None if secs is None or seconds[phase] is None else round(seconds[phase] + secs, 1)

    for d in diags:
        add("diagnosis", d, d["prompt_tokens"] + d["completion_tokens"])
    for a in attempts:
        for key in ("fix", "format_fix"):
            if a.get(key):
                add("repair", a[key], a[key]["prompt_tokens"] + a[key]["completion_tokens"])
        for key in ("replay", "format_replay"):
            if a.get(key):
                add("replay", a[key], a[key]["tokens"])
                tool_calls += a[key].get("tool_calls", 0)
    for d in (tokens, calls, seconds):
        vals = list(d.values())
        d["total"] = None if None in vals else round(sum(vals), 1) if d is seconds else sum(vals)
    return tokens, calls, seconds, tool_calls


def outcome(state):
    """One summary row per task (no traces)."""
    attempts = state.get("attempts") or []
    diags = [d for d in state["diagnoses"] if d]
    tokens, calls, seconds, tool_calls = _cost(diags, attempts)
    last = attempts[-1] if attempts else {}
    row = {"task_id": state["task"]["id"], "level": state["task"].get("level"), "mode": state["mode"],
           "attempt_cap": state["attempt_cap"], "status": state["status"],
           "prompt_version": PROMPT_VERSION if state["mode"] == "oracle" else HARM_PROMPT_VERSION,
           "faulty_steps": [d["faulty_step"] for d in diags], "vote": state["vote"],
           "decision": (state["vote"] or {}).get("decision"), "repaired": bool(attempts),
           "n_attempts": len(attempts), "final_answer": final_answer(state), "bucket": last.get("bucket"),
           "routes": [a["route"] for a in attempts], "tokens": tokens, "llm_calls": calls,
           "seconds": seconds, "tool_calls": tool_calls}
    if state["mode"] == "oracle":
        row["recovered"] = state["status"] == "recovered"
        row["recovered_at_attempt"] = next((a["attempt"] for a in attempts if a.get("correct")), None)
    return row
