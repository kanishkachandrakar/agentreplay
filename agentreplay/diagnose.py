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

Two modes. "oracle" (the default) uses the frozen v3 prompts above unchanged. "harm" runs on
every trace, correct or failed, so its prompts are the same prompts with neutral wording
("this run's answer has not been checked") and allow NONE with category "correct"; see the
harm-mode section below.
"""
import json
import re

from .agent import CODE_RE, FINAL_RE, _strip_think
from .checks import check_answer_format, format_route, is_noop
from .replay import localize_paths
from .scoring import extract

# Bump on any change to a prompt below; every result row records it. History: docs/prompt_log.md.
PROMPT_VERSION = "v3"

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


def render_trace(task, trace, max_output_chars=800, max_error_chars=400, max_tokens=MAX_TRACE_TOKENS,
                 mode="oracle"):
    """Compact text view of a failed run for the teacher.

    Built field by field from the task's question/constraints/format and each step, so gold
    answers and the scorer's fields (correct, per_answer, predicted, failure_type) cannot leak.
    Long traces get smaller output/error caps until they fit the token budget.
    mode="harm" ends with the neutral line instead of "marked incorrect".
    """
    text = _render(task, trace, max_output_chars, max_error_chars)
    while estimate_tokens(text) > max_tokens and max(max_output_chars, max_error_chars) > MIN_CAP:
        max_output_chars = max(MIN_CAP, max_output_chars // 2)
        max_error_chars = max(MIN_CAP, max_error_chars // 2)
        text = _render(task, trace, max_output_chars, max_error_chars)
    if _check_mode(mode) == "harm":
        assert text.endswith(ORACLE_LINE)
        text = text[: -len(ORACLE_LINE)] + NEUTRAL_LINE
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
  If the printed outputs already contain the values the question asks for and only the final
  answer line is malformed, label FINAL.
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
A data-loading or inspection step is the faulty step only if what it loaded or how it parsed the
data is itself wrong and later steps depend on it.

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


def diagnosis_messages(task, trace, prompt="forward", mode="oracle"):
    if prompt not in PROMPTS:
        raise ValueError(f"Unknown prompt {prompt!r}; choose from {tuple(PROMPTS)}.")
    harm = _check_mode(mode) == "harm"
    template = (HARM_PROMPTS if harm else PROMPTS)[prompt]
    user = template.format(trace=render_trace(task, trace, mode=mode), last_step=len(trace["steps"]) - 1)
    system = HARM_SYSTEM_DIAGNOSE if harm else SYSTEM_DIAGNOSE
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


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


def parse_diagnosis(text, n_steps, categories=CATEGORIES):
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
    if category not in categories:
        return None, f"category {obj.get('category')!r} is not one of {', '.join(categories)}"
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


def diagnose(task, trace, llm, prompt="forward", mode="oracle"):
    """Ask the teacher for the faulty step. Retries once on an unusable reply, then abstains.

    Abstaining means faulty_step=None (with category and reason None too).
    mode="harm" uses the neutral prompts and also accepts category "correct" (with NONE).
    """
    messages = diagnosis_messages(task, trace, prompt, mode)
    categories = HARM_CATEGORIES if mode == "harm" else CATEGORIES
    n_steps = len(trace["steps"])
    usage = _Usage(llm)
    raw = usage.chat(messages)
    result, why = parse_diagnosis(raw, n_steps, categories)
    if result is None:
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": RETRY.format(why=why, last_step=n_steps - 1)}]
        raw = usage.chat(messages)
        result, why = parse_diagnosis(raw, n_steps, categories)
    result = result or {"faulty_step": None, "category": None, "reason": None}
    return {**result, "prompt": prompt, "prompt_version": PROMPT_VERSION, "mode": mode, "model": llm.model,
            "raw": raw, "invalid": why, **usage.record()}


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
- Fix only step {k}. Do not compute results that belong to later steps; the agent will do those.
- Your code must change the computation the diagnosis says is wrong. Re-running the same code
  with new comments or extra print() calls is not a fix.
- Base every claim on the printed outputs above. If your fix depends on something they do not
  show (a column name, a data type, how values are written), check it and print it at the start
  of your code, and write the fix so it works with what the check finds.
- Follow the question and constraints exactly.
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
Use only values printed in the steps above. Do not invent values.
- Copy each value exactly as it was printed, with the same spacing and punctuation. Only round a
  number if the constraints ask for fewer decimals than were printed.
- Never wrap a value in quotation marks.
- Write a list of strings as its items separated by a comma and a space, e.g. @name[a, b].
- Write every @name from the format exactly once, with its value inside square brackets.

Reply with one line: FINAL ANSWER: followed by the answer."""

RETRY_CODE = "Your reply had no ```python code block. Reply with ONE ```python code block only."
RETRY_NOOP = ("Your code computes the same thing as the original step {k}: only comments or print() "
              "calls differ. Change the computation the diagnosis says is wrong. Reply with ONE "
              "```python code block only.")
RETRY_FINAL = ("Your reply had no answer in the @name[value] format. Reply with one line: "
               "FINAL ANSWER: followed by the answer in the format {format}")
RETRY_FINAL_FORMAT = ("Your answer does not follow the required format: {problems}. Reply with one "
                      "line: FINAL ANSWER: followed by the answer in the format {format}")


# ---- harm mode: the frozen prompts with neutral wording ----------------------------------------
# Harm mode runs on every trace, correct or failed, so no prompt may say the run failed. Each
# harm prompt is built from the frozen v3 prompt by swapping only the sentences below, so the two
# modes differ in exactly these places. The frozen prompts themselves are never changed.

MODES = ("oracle", "harm")
HARM_PROMPT_VERSION = "harm-v1"
ORACLE_LINE = "This run's final answer was marked incorrect."
NEUTRAL_LINE = "This run's answer has not been checked."
HARM_CATEGORIES = CATEGORIES + ("correct",)


def _check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {MODES}.")
    return mode


def _swap(text, *pairs):
    """Replace each `old` (which must occur exactly once) with `new`."""
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f"{old!r} occurs {text.count(old)} times in the frozen prompt, not once")
        text = text.replace(old, new)
    return text


_HARM_RULES = (
    ("  benchmark_issue).\n\nCounts as wrong:",
     "  benchmark_issue), or the run is right: every step is right and the final answer answers the\n"
     "  question in the required format (category correct).\n\nCounts as wrong:"),
    ('- benchmark_issue: the question is ambiguous or unanswerable as asked (use "NONE")',
     '- benchmark_issue: the question is ambiguous or unanswerable as asked (use "NONE")\n'
     '- correct: the run is right and there is nothing to fix (use "NONE")'),
)
HARM_SYSTEM_DIAGNOSE = _swap(SYSTEM_DIAGNOSE, ("You review failed runs of", "You review runs of"))
HARM_PROMPT_FORWARD = _swap(
    PROMPT_FORWARD,
    ("Here is a failed run.", "Here is a run."),
    ("Find the faulty step. Read", "Decide whether the run has a faulty step. Read"),
    ("independent mistakes, name the earlier one.\n",
     "independent mistakes, name the earlier one. If no step is wrong and the final answer is\n"
     "right, answer \"NONE\" with category correct.\n"),
    *_HARM_RULES)
HARM_PROMPT_BACKWARD = _swap(
    PROMPT_BACKWARD,
    ("Here is a failed run.", "Here is a run."),
    ("Find the faulty step by working backwards. Start from the final answer, which is wrong: decide\n"
     "which value in it is wrong",
     "Decide whether the run has a faulty step by working backwards. Start from the final answer:\n"
     "decide whether a value in it is wrong, and which"),
    ('"FINAL".\n\nHow to label:',
     '"FINAL". If no value is wrong and the final answer is right, answer "NONE" with category\n'
     'correct.\n\nHow to label:'),
    *_HARM_RULES)
HARM_PROMPTS = {"forward": HARM_PROMPT_FORWARD, "backward": HARM_PROMPT_BACKWARD}
HARM_SYSTEM_REPAIR = _swap(SYSTEM_REPAIR, ("You fix failed runs of", "You repair runs of"))
HARM_REPAIR_CODE_PROMPT = _swap(REPAIR_CODE_PROMPT, ("Here is a failed run.", "Here is a run."))
HARM_REPAIR_FINAL_PROMPT = _swap(REPAIR_FINAL_PROMPT, ("Here is a failed run.", "Here is a run."))


def repair_messages(task, trace, diagnosis, mode="oracle", note=None):
    """The repair prompt. `note` (e.g. how a previous repair attempt ended) is appended to it."""
    k = diagnosis["faulty_step"]
    harm = _check_mode(mode) == "harm"
    view = render_trace(task, trace, mode=mode)
    if k == "FINAL":
        template = HARM_REPAIR_FINAL_PROMPT if harm else REPAIR_FINAL_PROMPT
        user = template.format(trace=view, category=diagnosis.get("category"),
                               reason=diagnosis.get("reason"), format=task["format"])
    else:
        namespace = NAMESPACE_FIRST if k == 0 else NAMESPACE_AFTER.format(prev=k - 1)
        template = HARM_REPAIR_CODE_PROMPT if harm else REPAIR_CODE_PROMPT
        user = template.format(trace=view, k=k, category=diagnosis.get("category"),
                               reason=diagnosis.get("reason"), namespace=namespace)
    if note:
        user += "\n\n" + note
    system = HARM_SYSTEM_REPAIR if harm else SYSTEM_REPAIR
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def extract_code(text):
    m = CODE_RE.search(_strip_think(text or ""))
    return m.group(1) if m else None


def extract_answer(text):
    """The @name[value] pairs of a reply, rewritten as one clean answer line (or None)."""
    text = _strip_think(text or "")
    m = FINAL_RE.search(text)
    pairs = extract(m.group(1) if m else text)
    return " ".join(f"@{k}[{v}]" for k, v in pairs.items()) or None


def _judge_code(raw, original, task, k):
    """(code, problem, retry message): problem is None, "missing" or "noop"."""
    code = extract_code(raw)
    if code is None:
        return None, "missing", RETRY_CODE
    # The teacher copies CSV paths from the trace, which may be from another machine.
    code = localize_paths(code, task)
    if is_noop(localize_paths(original, task), code):
        return code, "noop", RETRY_NOOP.format(k=k)
    return code, None, None


def _judge_final(raw, task, check_format):
    """(answer, problem, retry message): problem is None, "missing" or "format"."""
    answer = extract_answer(raw)
    if answer is None:
        return None, "missing", RETRY_FINAL.format(format=task["format"])
    problems = check_answer_format(answer, task["format"]) if check_format else []
    if problems:
        return answer, "format", RETRY_FINAL_FORMAT.format(problems="; ".join(problems), format=task["format"])
    return answer, None, None


def repair(task, trace, diagnosis, llm, check_format=True, mode="oracle", note=None):
    """Turn a diagnosis into a repair that replay() accepts.

    Returns one of
      {"kind": "code", "step": k, "repaired_code": ...}
      {"kind": "final_answer", "repaired_answer": ..., "format_ok": bool}
      {"kind": "abstain", "abstain": why}
    plus the teacher's raw reply, token counts and repair_noop. Pass replay_kwargs(fix) to replay().

    One retry, with feedback, if the reply has no code block / no @name[value] answer, if the
    code is a no-op (only comments or print() calls differ from step k), or if the answer fails
    the format check (check_format=False turns that check off). After the retry, no code or a
    second no-op abstains; an answer that still fails the format check is kept (format_ok False).
    mode and note go to repair_messages() (harm-mode wording; a note appended to the prompt).
    """
    k = diagnosis.get("faulty_step")
    usage = _Usage(llm)
    base = {"prompt_version": PROMPT_VERSION, "repair_noop": False, "raw": None}
    if k is None or k == "NONE":
        why = "no usable diagnosis" if k is None else f"diagnosis is NONE ({diagnosis.get('category')})"
        return {"kind": "abstain", "abstain": why, **base, **usage.record()}
    if k != "FINAL" and not (isinstance(k, int) and 0 <= k < len(trace["steps"])):
        return {"kind": "abstain", "abstain": f"step {k!r} is not in the trace", **base, **usage.record()}

    if k == "FINAL":
        def judge(raw):
            return _judge_final(raw, task, check_format)
    else:
        def judge(raw):
            return _judge_code(raw, trace["steps"][k]["code"], task, k)

    messages = repair_messages(task, trace, diagnosis, mode, note)
    raw = usage.chat(messages)
    value, problem, retry = judge(raw)
    seen = {problem}
    if problem:
        messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": retry}]
        raw = usage.chat(messages)
        value, problem, _ = judge(raw)
        seen.add(problem)

    if problem == "noop":
        out = {"kind": "abstain", "abstain": "repair only changed comments or print() calls (no-op)"}
    elif value is None:
        out = {"kind": "abstain", "abstain": "teacher gave no usable repair"}
    elif k == "FINAL":
        out = {"kind": "final_answer", "repaired_answer": value, "format_ok": problem != "format"}
    else:
        out = {"kind": "code", "step": k, "repaired_code": value}
    return {**out, **base, "raw": raw, "repair_noop": "noop" in seen, **usage.record()}


def replay_kwargs(fix):
    """The arguments of replay() for a repair: replay(task, trace, fix.get("step"), llm, **replay_kwargs(fix))."""
    return {key: fix[key] for key in ("repaired_code", "repaired_answer") if key in fix}


# ---- the format check on any answer ------------------------------------------------------------

FORMAT_REASON = "The final answer does not follow the required format: {problems}."


def final_diagnosis(problems):
    """The diagnosis the format check hands to repair(): FINAL, category format, its problems."""
    return {"faulty_step": "FINAL", "category": "format",
            "reason": FORMAT_REASON.format(problems="; ".join(problems))}


def format_fix(task, trace, final_answer, llm=None):
    """Route one answer with the format check and, if it is a format-only failure, repair it.

    Works on any run with the pilot's trace layout (pilot, baselines, replays): `trace` gives the
    steps and printed outputs, `final_answer` is the answer to check (e.g. a baseline attempt's).
    Returns checks.format_route()'s {"route", "reason", "problems"} plus
      "repaired_answer": the FINAL repair's answer, or None if not routed there or no llm given,
      "format_ok": whether that answer passes the format check (None if no repair),
      "fix": repair()'s full result (None if no repair), with tokens and the teacher's reply.
    Without `llm` only the routing decision is made (no model calls). The repair prompt says the
    answer was marked incorrect, so call it on failed runs. No gold is used.
    To score the repaired run: replay(task, trace, None, repaired_answer=...) and score() as usual.
    """
    out = {**format_route(task, trace, final_answer), "repaired_answer": None, "format_ok": None, "fix": None}
    if out["route"] != "format_check" or llm is None:
        return out
    fix = repair(task, {**trace, "final_answer": final_answer}, final_diagnosis(out["problems"]), llm,
                 check_format=True)
    out.update(fix=fix, repaired_answer=fix.get("repaired_answer"), format_ok=fix.get("format_ok"))
    return out
