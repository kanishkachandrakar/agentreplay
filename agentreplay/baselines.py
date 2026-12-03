"""RQ1 baselines: restart from scratch, retry from the final error only, and let the teacher
restart from scratch.

All baselines start a brand-new run in a clean executor, so none sees the steps of the failed run:

- restart:         the frozen worker, the original task prompt, sampled with a new seed.
- error_only:      the frozen worker, the original task prompt plus a short note on how the failed
                   run ended (its final answer, and the error message of its last step if it had one).
- teacher_restart: the teacher model (qwen3:14b) in the worker's place, the original task prompt,
                   with the same harness and sampling as restart. It asks whether the repair
                   method's gains come from the trace, or just from a stronger model.

The note is built only from the end of the trace. It never reads gold answers or the
per-answer scores stored in pilot traces. The one piece of scorer information it carries is
"this run failed", the same oracle signal that triggers the repair method.

Retries need sampling. The frozen worker runs at temperature 0, so a restart with the same
settings would reproduce the failed run token for token. The model weights stay frozen; only
decoding changes (RETRY_SAMPLING, with seed = attempt number). Which model a method runs is in
METHOD_MODELS; the runner picks it, so run_baseline() itself works with any model.
"""
import time

import requests

from .agent import OllamaLLM, continue_agent, initial_messages, new_trace, ollama_headers
from .executor import Executor
from .scoring import extract

FROZEN_WORKER = {"model": "qwen3:8b", "id": "500a1f067a9f"}
FROZEN_TEACHER = {"model": "qwen3:14b", "id": "bdbd181c33f2"}  # the diagnoser/repairer in run_repair

# Qwen3 model card, non-thinking mode (the worker calls Ollama with think=False).
RETRY_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}

METHODS = ("restart", "error_only", "teacher_restart")
METHOD_MODELS = {"restart": FROZEN_WORKER, "error_only": FROZEN_WORKER, "teacher_restart": FROZEN_TEACHER}
MAX_NOTE_ANSWER = 500


def sampling_llm(model=FROZEN_WORKER["model"], seed=1, host="http://localhost:11434"):
    """The frozen worker with retry sampling and the given seed."""
    llm = OllamaLLM(model=model, host=host, temperature=RETRY_SAMPLING["temperature"], seed=seed)
    llm.options.update({k: v for k, v in RETRY_SAMPLING.items() if k != "temperature"})
    return llm


def check_model(model=FROZEN_WORKER["model"], expected_id=FROZEN_WORKER["id"],
                host="http://localhost:11434"):
    """Stop unless Ollama serves `model` with the frozen ID. Returns (digest, ollama_version).

    `ollama list` shows the first 12 characters of the model digest as its ID.
    With expected_id=None the ID is only looked up, not checked (used for the teacher models).
    """
    headers = ollama_headers(host)
    models = requests.get(f"{host}/api/tags", headers=headers, timeout=30).json().get("models", [])
    match = [m for m in models if model in (m.get("name"), m.get("model"))]
    if not match:
        raise RuntimeError(f"Ollama has no model named {model!r}. Run: ollama pull {model}")
    digest = match[0].get("digest", "").removeprefix("sha256:")
    if expected_id is not None and not digest.startswith(expected_id):
        raise RuntimeError(f"{model} has ID {digest[:12]}, but the frozen ID is {expected_id}. "
                           "The tag was updated upstream; do not run baselines on this model.")
    version = requests.get(f"{host}/api/version", headers=headers, timeout=30).json().get("version")
    return digest, version


class CountingLLM:
    """Wraps an LLM and counts its calls and tokens."""

    def __init__(self, llm):
        self.llm, self.model = llm, llm.model
        self.calls = self.prompt_tokens = self.completion_tokens = 0

    def chat(self, messages):
        reply, usage = self.llm.chat(messages)
        self.calls += 1
        self.prompt_tokens += usage["prompt_tokens"]
        self.completion_tokens += usage["completion_tokens"]
        return reply, usage


def ending_note(failed_trace):
    """Describe how a failed run ended, using only the end of its trace.

    Reads stop_reason, final_answer and the last step's error. Never reads gold answers or the
    `correct` / `per_answer` / `predicted` fields that scoring adds to a trace.
    """
    steps = failed_trace["steps"]
    parts = ["A previous attempt at this task failed."]
    if failed_trace.get("stop_reason") == "max_steps":
        parts.append(f"It used all {len(steps)} steps without giving a FINAL ANSWER.")
    else:
        answer = (failed_trace.get("final_answer") or "").strip()
        if len(answer) > MAX_NOTE_ANSWER:
            answer = answer[:MAX_NOTE_ANSWER] + " ...[truncated]"
        if extract(answer):
            parts.append(f"Its final answer was marked incorrect:\n{answer}")
        else:
            parts.append("Its final answer could not be read in the required format:\n"
                         f"{answer or '(empty)'}")
    last_error = steps[-1].get("error") if steps else None
    if last_error:
        parts.append(f"Its last step ended with this error:\n{last_error}")
    parts.append("Solve the task again from the start, and avoid the same mistake.")
    return "\n\n".join(parts)


def fresh_run(task, llm, note=None, max_steps=8, timeout=60):
    """One new worker run from step 0 in a clean executor. `note` is added to the task prompt."""
    messages = initial_messages(task)
    if note:
        messages[-1] = {"role": "user", "content": f"{messages[-1]['content']}\n\n{note}"}
    counter = CountingLLM(llm)
    trace = new_trace(task, counter)
    t0 = time.time()
    continue_agent(counter, messages, Executor(timeout=timeout), trace, start_step=0,
                   max_steps=max_steps)
    trace["seconds"] = round(time.time() - t0, 1)
    trace["cost"] = {"llm_calls": counter.calls, "prompt_tokens": counter.prompt_tokens,
                     "completion_tokens": counter.completion_tokens,
                     "tool_calls": sum(s["code"] is not None for s in trace["steps"])}
    return trace


def run_baseline(method, task, llm, failed_trace=None, max_steps=8, timeout=60):
    """Run one baseline attempt and return its trace (unscored)."""
    if method in ("restart", "teacher_restart"):
        note = None
    elif method == "error_only":
        if failed_trace is None:
            raise ValueError("error_only needs the failed trace of this task.")
        if failed_trace["task_id"] != task["id"]:
            raise ValueError(f"Trace is for task {failed_trace['task_id']}, not {task['id']}.")
        if failed_trace.get("correct"):
            raise ValueError(f"Task {task['id']} was answered correctly; error_only is for failed runs.")
        note = ending_note(failed_trace)
    else:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}.")
    trace = fresh_run(task, llm, note, max_steps=max_steps, timeout=timeout)
    trace["baseline"] = {"method": method, "note": note}
    return trace
