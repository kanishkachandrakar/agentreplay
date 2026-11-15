"""Diagnose a failed run (find the faulty step) and repair it, using a teacher LLM.

A diagnosis follows the label scheme of docs/labeling_guide.md, so it can be scored against the
human labels (RQ2) and fed straight to replay:
  - faulty_step = k        -> repair() writes new code for step k  -> replay(task, trace, k, ...)
  - faulty_step = "FINAL"  -> repair() rewrites the final answer   -> replay(..., repaired_answer=...)
  - faulty_step = "NONE"   -> nothing to repair (budget or benchmark issue): abstain
  - faulty_step = None     -> the teacher gave no usable answer: abstain

The teacher sees the task and the steps, never gold answers or the scorer's per-answer
results. The one oracle signal it gets is "this run's final answer was marked incorrect",
the same signal the baselines get.
"""
import json
import re

from .agent import CODE_RE, FINAL_RE, _strip_think
from .replay import localize_paths
from .scoring import extract

CATEGORIES = ("comprehension", "data_handling", "method", "code_error", "format", "budget",
              "benchmark_issue")
MAX_TRACE_TOKENS = 12000
CHARS_PER_TOKEN = 3.5
MIN_CAP = 50
CTX_MARGIN = 512  # prompt_tokens this close to num_ctx means Ollama probably cut the prompt


# ---- the trace, as the teacher sees it ---------------------------------------------------------

def _clip(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _render(task, trace, max_output_chars, max_error_chars):
    lines = [f"QUESTION: {task['question']}", f"CONSTRAINTS: {task['constraints']}",
             f"REQUIRED FORMAT: {task['format']}", f"CSV FILE: {task['csv_path']}"]
    for s in trace["steps"]:
        lines += ["", f"=== STEP {s['step']} ==="]
        if s.get("thought"):
            lines += ["-- thought --", s["thought"].strip()]
        if s.get("code") is None:
            lines.append("(no code block; the agent was asked to write code or answer)")
            continue
        lines += ["-- code --", s["code"].rstrip(),
                  "-- output --", _clip((s.get("output") or "(no output)").rstrip(), max_output_chars)]
        if s.get("error"):
            lines += ["-- error --", _clip(s["error"], max_error_chars)]
    answer = trace.get("final_answer")
    lines += ["", "=== END ===", f"STOP REASON: {trace.get('stop_reason')}",
              f"FINAL ANSWER: {answer if answer is not None else '(none)'}",
              "This run's final answer was marked incorrect."]
    return "\n".join(lines)


def estimate_tokens(text):
    return int(len(text) / CHARS_PER_TOKEN)


def render_trace(task, trace, max_output_chars=800, max_error_chars=400, max_tokens=MAX_TRACE_TOKENS):
    """Compact text view of a failed run for the teacher.

    Built field by field from the task's question/constraints/format and each step, so gold
    answers and the scorer's fields (correct, per_answer, predicted, failure_type) cannot leak.
    Long traces get smaller output/error caps until they fit the token budget.
    """
    text = _render(task, trace, max_output_chars, max_error_chars)
    while estimate_tokens(text) > max_tokens and max(max_output_chars, max_error_chars) > MIN_CAP:
        max_output_chars = max(MIN_CAP, max_output_chars // 2)
        max_error_chars = max(MIN_CAP, max_error_chars // 2)
        text = _render(task, trace, max_output_chars, max_error_chars)
    return text


# ---- diagnosis prompts -------------------------------------------------------------------------

SYSTEM_DIAGNOSE = ("You review failed runs of a data-analysis agent that answers questions about a "
                   "CSV file by writing Python step by step. You reply with JSON only.")

RULES = """How to label:
- A step number k: step k's code or decision is wrong given what the agent knew at that point, and
  the run never recovered from it. If step k had been done right and the agent carried on, it
  would plausibly have reached the right answer.
- "FINAL": the steps printed the right values, but the final answer text is wrong (wrong format or
  key, wrong rounding or precision, a value copied wrongly, or prose instead of @name[value]).
- "NONE": there is no step to fix: every step was reasonable but the run ran out of steps
  (category budget), or the question is ambiguous or unanswerable as asked (category
  benchmark_issue).

Counts as wrong: misreading the question or ignoring a constraint; wrong column, rows, filter,
grouping, data type or missing-value handling; wrong statistic, test, formula or parameter; an
error the agent never fixed, including one it repeated until it ran out of steps. A step that
runs without an error but computes the wrong thing is wrong.
Does not count: harmless exploration (head, info, printing columns); inefficiency or style; an
error the agent fixed in a later step; a step that is right for its input but carries forward a
wrong value from an earlier step (blame the earlier step). A step with no code block is almost
never the answer.

Categories:
- comprehension: misread the question or ignored a constraint
- data_handling: wrong column, rows, filter, grouping, data type or missing values
- method: wrong statistic, test, formula or parameter
- code_error: an exception or bug the agent never fixed
- format: right values, wrong final-answer format, key or precision (use "FINAL")
- budget: all steps reasonable, but the run ran out of steps (use "NONE")
- benchmark_issue: the question is ambiguous or unanswerable as asked (use "NONE")"""

ANSWER_SPEC = """Steps are numbered 0 to {last_step}. Reply with JSON only, no other text:
{{"faulty_step": <step number> or "FINAL" or "NONE", "category": "<one category>", "reason": "<one sentence>"}}"""

PROMPT_FORWARD = """Here is a failed run.

{trace}

Find the faulty step. Read the steps in order, starting at step 0. For each step, ask: is this
code or decision right for this task, and is its output what a correct solution would produce?
Name the EARLIEST step that is wrong and that the run never recovered from. If there are two
independent mistakes, name the earlier one.

""" + RULES + "\n\n" + ANSWER_SPEC

PROMPT_BACKWARD = """Here is a failed run.

{trace}

Find the faulty step by working backwards. Start from the final answer, which is wrong: decide
which value in it is wrong (if there is no final answer, start from the last step). Find the step
whose output that value came from, then the step that produced that step's input, and so on back
towards step 0. The faulty step is the step that FIRST produced the bad value or made the bad
decision. If the steps printed the right values and only the final answer text is wrong, answer
"FINAL".

""" + RULES + "\n\n" + ANSWER_SPEC

PROMPTS = {"forward": PROMPT_FORWARD, "backward": PROMPT_BACKWARD}

RETRY = ("That reply could not be used: {why}. Reply again with only the JSON object, "
         "with faulty_step from 0 to {last_step}, \"FINAL\" or \"NONE\".")


def diagnosis_messages(task, trace, prompt="forward"):
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt {prompt!r}; choose from {tuple(PROMPTS)}.")
    user = PROMPTS[prompt].format(trace=render_trace(task, trace), last_step=len(trace["steps"]) - 1)
    return [{"role": "system", "content": SYSTEM_DIAGNOSE}, {"role": "user", "content": user}]


# ---- parsing -----------------------------------------------------------------------------------

def find_json(text):
    """The first JSON object in a reply, ignoring <think> blocks, ``` fences and text around it."""
    text = _strip_think(text or "")
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_diagnosis(text, n_steps):
    """Return (diagnosis dict, None) or (None, why it is invalid)."""
    obj = find_json(text)
    if obj is None:
        return None, "no JSON object found"
    step = obj.get("faulty_step")
    if isinstance(step, str) and step.strip().upper() in ("FINAL", "NONE"):
        step = step.strip().upper()
    elif isinstance(step, str) and step.strip().isdigit():
        step = int(step.strip())
    if isinstance(step, bool) or not (step in ("FINAL", "NONE") or isinstance(step, int)):
        return None, f"faulty_step {obj.get('faulty_step')!r} is not a step number, FINAL or NONE"
    if isinstance(step, int) and not 0 <= step < n_steps:
        return None, f"step {step} does not exist (steps are 0 to {n_steps - 1})"
    category = str(obj.get("category", "")).strip().lower()
    if category not in CATEGORIES:
        return None, f"category {obj.get('category')!r} is not one of {', '.join(CATEGORIES)}"
    return {"faulty_step": step, "category": category, "reason": str(obj.get("reason", "")).strip()}, None


# ---- calls -------------------------------------------------------------------------------------

def _num_ctx(llm):
    return (getattr(llm, "options", None) or {}).get("num_ctx")


class _Usage:
    """Token and call counts over the teacher calls of one diagnose() or repair()."""

    def __init__(self, llm):
        self.llm, self.num_ctx = llm, _num_ctx(llm)
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.overflow = False

    def chat(self, messages):
        reply, usage = self.llm.chat(messages)
        self.calls += 1
        self.prompt_tokens += usage["prompt_tokens"]
        self.completion_tokens += usage["completion_tokens"]
        if self.num_ctx and usage["prompt_tokens"] >= self.num_ctx - CTX_MARGIN:
            self.overflow = True
        return reply

    def record(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "llm_calls": self.calls, "context_overflow": self.overflow}


def diagnose(task, trace, llm, prompt="forward"):
    """Ask the teacher for the faulty step. Retries once on an unusable reply, then abstains.

    Abstaining means faulty_step=None (with category and reason None too).
    """
    messages = diagnosis_messages(task, trace, prompt)
    n_steps = len(trace["steps"])
    usage = _Usage(llm)
    raw = usage.chat(messages)
    result, why = parse_diagnosis(raw, n_steps)
    if result is None:
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": RETRY.format(why=why, last_step=n_steps - 1)}]
        raw = usage.chat(messages)
        result, why = parse_diagnosis(raw, n_steps)
    result = result or {"faulty_step": None, "category": None, "reason": None}
    return {**result, "prompt": prompt, "model": llm.model, "raw": raw, "invalid": why, **usage.record()}


# ---- repair ------------------------------------------------------------------------------------

SYSTEM_REPAIR = ("You fix failed runs of a data-analysis agent that answers questions about a CSV "
                 "file by writing Python step by step.")

REPAIR_CODE_PROMPT = """Here is a failed run.

{trace}

A reviewer found the faulty step:
- faulty step: {k}
- category: {category}
- reason: {reason}

Write new code to replace step {k}. {namespace} Steps after step {k} are thrown away: the agent
will continue from your step and see what it prints.
- Fix the problem above, following the question and constraints exactly.
- print() every value you compute, with a short label.
- Do not write the final answer; the agent will do that.

Reply with ONE ```python code block and nothing else."""

NAMESPACE_FIRST = "Your code runs first, in a fresh Python session with nothing defined yet."
NAMESPACE_AFTER = ("Your code runs in the same Python session as steps 0 to {prev}, right after they "
                   "are re-run exactly as shown, so every variable and import they created exists.")

REPAIR_FINAL_PROMPT = """Here is a failed run.

{trace}

A reviewer found that the steps printed the right values but the final answer is wrong:
- category: {category}
- reason: {reason}

Write the corrected final answer in exactly the required format: {format}
Use only values printed in the steps above, rounded as the constraints ask. Do not invent values.

Reply with one line: FINAL ANSWER: followed by the answer."""

RETRY_CODE = "Your reply had no ```python code block. Reply with ONE ```python code block only."
RETRY_FINAL = ("Your reply had no answer in the @name[value] format. Reply with one line: "
               "FINAL ANSWER: followed by the answer in the format {format}")


def repair_messages(task, trace, diagnosis):
    k = diagnosis["faulty_step"]
    view = render_trace(task, trace)
    if k == "FINAL":
        user = REPAIR_FINAL_PROMPT.format(trace=view, category=diagnosis.get("category"),
                                          reason=diagnosis.get("reason"), format=task["format"])
    else:
        namespace = NAMESPACE_FIRST if k == 0 else NAMESPACE_AFTER.format(prev=k - 1)
        user = REPAIR_CODE_PROMPT.format(trace=view, k=k, category=diagnosis.get("category"),
                                         reason=diagnosis.get("reason"), namespace=namespace)
    return [{"role": "system", "content": SYSTEM_REPAIR}, {"role": "user", "content": user}]


def extract_code(text):
    m = CODE_RE.search(_strip_think(text or ""))
    return m.group(1) if m else None


def extract_answer(text):
    """The @name[value] pairs of a reply, rewritten as one clean answer line (or None)."""
    text = _strip_think(text or "")
    m = FINAL_RE.search(text)
    pairs = extract(m.group(1) if m else text)
    return " ".join(f"@{k}[{v}]" for k, v in pairs.items()) or None


def repair(task, trace, diagnosis, llm):
    """Turn a diagnosis into a repair that replay() accepts.

    Returns one of
      {"kind": "code", "step": k, "repaired_code": ...}
      {"kind": "final_answer", "repaired_answer": ...}
      {"kind": "abstain", "abstain": why}
    plus the teacher's raw reply and token counts. Pass replay_kwargs(fix) to replay().
    Retries once if the reply has no code block / no @name[value] answer, then abstains.
    """
    k = diagnosis.get("faulty_step")
    usage = _Usage(llm)
    if k is None or k == "NONE":
        why = "no usable diagnosis" if k is None else f"diagnosis is NONE ({diagnosis.get('category')})"
        return {"kind": "abstain", "abstain": why, "raw": None, **usage.record()}
    if k != "FINAL" and not (isinstance(k, int) and 0 <= k < len(trace["steps"])):
        return {"kind": "abstain", "abstain": f"step {k!r} is not in the trace", "raw": None, **usage.record()}

    messages = repair_messages(task, trace, diagnosis)
    parse = extract_answer if k == "FINAL" else extract_code
    retry = RETRY_FINAL.format(format=task["format"]) if k == "FINAL" else RETRY_CODE
    raw = usage.chat(messages)
    value = parse(raw)
    if value is None:
        messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": retry}]
        raw = usage.chat(messages)
        value = parse(raw)

    if value is None:
        out = {"kind": "abstain", "abstain": "teacher gave no usable repair"}
    elif k == "FINAL":
        out = {"kind": "final_answer", "repaired_answer": value}
    else:
        # The teacher copies CSV paths from the trace, which may be from another machine.
        out = {"kind": "code", "step": k, "repaired_code": localize_paths(value, task)}
    return {**out, "raw": raw, **usage.record()}


def replay_kwargs(fix):
    """The arguments of replay() for a repair: replay(task, trace, fix.get("step"), llm, **replay_kwargs(fix))."""
    return {key: fix[key] for key in ("repaired_code", "repaired_answer") if key in fix}
