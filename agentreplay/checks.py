"""Deterministic checks on repairs and answers. No LLM calls and no gold answers.

- is_noop:             a repaired step that only changes comments, blank lines or print() calls.
- whole_task:          a repaired step that already printed the whole answer (analysis only).
- check_answer_format: an answer that the scorer cannot read as the task's @name[value] list.
- format_only_failure: a malformed answer whose values were all printed, so only the answer
                       line needs fixing (routes a run to the FINAL repair before any code repair).
"""
import ast
import re

from .scoring import extract

# ---- no-op repairs -----------------------------------------------------------------------------


def _is_print(node):
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name) and node.value.func.id == "print")


class _DropPrints(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        for field in ("body", "orelse", "finalbody"):
            stmts = getattr(node, field, None)
            if isinstance(stmts, list) and stmts and all(isinstance(s, ast.stmt) for s in stmts):
                kept = [s for s in stmts if not _is_print(s)]
                if not kept and field == "body" and not isinstance(node, ast.Module):
                    kept = [ast.Pass()]
                setattr(node, field, kept)
        return node


def _normalize_lines(code):
    """Fallback for code that does not parse: drop comments, blank lines and print-only lines."""
    out = []
    for line in code.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if line and not line.startswith("print("):
            out.append(line)
    return "\n".join(out)


def normalize_code(code):
    """Code with comments, blank lines and print() statements removed, in a canonical layout."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return _normalize_lines(code or "")
    return ast.unparse(_DropPrints().visit(tree))


def is_noop(original, repaired):
    """True if the repair computes exactly what the original step computed."""
    if original is None or repaired is None:
        return False
    return normalize_code(original) == normalize_code(repaired)


# ---- whole-task repairs (analysis only) --------------------------------------------------------

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
QUOTES = "'\""


def value_in_output(value, output):
    """True if an answer value appears in printed output, as text or as a number at its precision."""
    value = value.strip().strip(QUOTES)
    if value and value in output:
        return True
    try:
        target = float(value)
    except ValueError:
        return False
    places = len(value.split(".")[1]) if "." in value else 0
    return any(round(float(n), places) == round(target, places) for n in NUMBER_RE.findall(output))


def whole_task(replayed, k):
    """True if repaired step k already printed every final-answer value and the worker then
    answered without running more code: the teacher solved the task, not just the step."""
    answer = extract(replayed.get("final_answer"))
    steps = replayed["steps"]
    if not answer or replayed.get("stop_reason") != "answered" or not 0 <= k < len(steps):
        return False
    output = steps[k].get("output") or ""
    more_code = any(s.get("code") is not None for s in steps[k + 1:])
    return not more_code and all(value_in_output(v, output) for v in answer.values())


# ---- answer format -----------------------------------------------------------------------------

TEMPLATE_NAME_RE = re.compile(r"@+(\w+)\[")


def answer_names(fmt):
    """The @names a task's format string asks for, in order. A doubled @ in the template is fine."""
    return list(dict.fromkeys(TEMPLATE_NAME_RE.findall(fmt or "")))


def check_answer_format(answer, fmt):
    """Problems that stop the scorer reading `answer` as the task's @name[value] list ([] if none).

    Every name in the format must appear exactly once, followed by a bracketed, unquoted value.
    On all 257 DABench templates, a template-following answer passes except on tasks 550 and 760,
    whose gold values are themselves quoted (a known cost of failing quoted values). One or more @ before a name is accepted, since the scorer's pattern finds
    the name after a doubled @ too (and one DABench template has a doubled @).
    """
    problems = []
    names = answer_names(fmt)
    tokens = re.findall(r"@+(\w+)", answer or "")
    for name in names:
        # "@neu_corr0.42" is the name with its value run in (no brackets), unless that longer
        # token is itself one of the template's names.
        mentions = sum(t == name or (t.startswith(name) and t[len(name)].isdigit() and t not in names)
                       for t in tokens)
        if mentions == 0:
            problems.append(f"@{name} is missing")
            continue
        if mentions > 1:
            problems.append(f"@{name} appears {mentions} times")
        m = re.search(rf"@+{name}\[(.*?)\]", answer, re.DOTALL)
        if m is None:
            problems.append(f"@{name} has no [value] in square brackets")
            continue
        value = m.group(1).strip()  # may be empty: some gold answers are [] (e.g. no outliers)
        if len(value) >= 2 and value[0] in QUOTES and value[-1] in QUOTES:
            problems.append(f"@{name} has a quoted value ({value[:40]}); write it without quotes")
    return problems


# ---- routing: is a malformed answer only a format problem? -------------------------------------

QUOTED_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
DICT_KEY_RE = re.compile(r"""(['"])[^'"]*\1\s*:""")


def answer_values(answer, fmt):
    """The values written in a possibly malformed answer, as strings, in order (not deduplicated).

    Lenient on purpose: it reads values whatever the brackets, so `@a0.42`, `@111[111]`,
    `{'x': 1, 'y': 2}` and `['Kuwait', 'Saudi Arabia']` all give their values. Template names,
    other @names and dict keys are not values.
    """
    text = answer or ""
    for name in sorted(answer_names(fmt), key=len, reverse=True):
        text = re.sub(rf"@+{name}", " ", text)
    text = re.sub(r"@+[A-Za-z_]\w*", " ", text)  # other @names (a numeric "@111" stays a value)
    text = DICT_KEY_RE.sub(" ", text)
    values = [a or b for a, b in QUOTED_RE.findall(text)]
    text = QUOTED_RE.sub(" ", text)
    values += NUMBER_RE.findall(text)
    for inside in re.findall(r"\[([^\]]*)\]", NUMBER_RE.sub(" ", text)):
        values += [w.strip() for w in inside.split(",") if w.strip() and re.search(r"[A-Za-z]", w)]
    return values


def format_only_failure(answer, fmt, printed):
    """True if `answer` fails the format check but holds a value for every @name in the format,
    each of which appears in `printed` (the run's printed outputs).

    Then only the answer line is wrong and the FINAL repair can rebuild it from printed values.
    Otherwise (fewer values than names, or a value never printed, e.g. a copied placeholder) the
    run follows its diagnosis. No gold is used.
    """
    if answer is None or not check_answer_format(answer, fmt):
        return False
    values = answer_values(answer, fmt)
    return len(values) >= len(answer_names(fmt)) and all(value_in_output(v, printed) for v in values)


def printed_outputs(trace):
    return "\n".join(s.get("output") or "" for s in trace["steps"])


def format_route(task, trace, final_answer):
    """The format check's routing decision for one answer, deterministic, no LLM, no gold.

    Returns {"route", "reason", "problems"}:
      route "format_check": the answer is malformed but every value in it was printed
        (a format-only failure); the FINAL (answer-line) repair can fix it.
      route "diagnosis": anything else; reason says which case:
        "no_answer" (None, e.g. the run hit the step limit), "well_formed" (passes the check),
        or "not_format_only" (malformed, but a value is missing or was never printed).
    `trace` supplies the printed outputs (its "steps"); `final_answer` is checked, not
    trace["final_answer"], so the same trace can be checked against any answer.
    """
    if final_answer is None:
        return {"route": "diagnosis", "reason": "no_answer", "problems": []}
    problems = check_answer_format(final_answer, task["format"])
    if not problems:
        return {"route": "diagnosis", "reason": "well_formed", "problems": []}
    if format_only_failure(final_answer, task["format"], printed_outputs(trace)):
        return {"route": "format_check", "reason": "format_only", "problems": problems}
    return {"route": "diagnosis", "reason": "not_format_only", "problems": problems}
