"""The format check on baseline attempts (dev), so the baselines and the repair method are
compared on equal terms.

The repair method passes a failed run's answer through a deterministic format check: if the answer
breaks the task's @name[value] format but every value in it was printed (a format-only failure),
the teacher rewrites only the answer line (the FINAL repair, agentreplay.diagnose.format_fix).
This script gives every failed baseline attempt the same treatment and reports each baseline with
and without it.

Usage (from the repo root, with Ollama running and qwen3:14b pulled):
    python -m scripts.format_check_baselines --dir <baselines folder>
    python -m scripts.format_check_baselines --dir <baselines folder> --routing_only   (no model calls)
    python -m scripts.format_check_baselines --dir <held-out baselines folder> --split heldout

<dir> holds <method>.jsonl and <method>/trace_<id>_a<n>.json for each baseline, as written by
run_baselines. The traces are git-ignored, so point --dir at the Drive copy.
Each failed attempt gets one row in <dir>/<method>_format_check.jsonl; correct attempts are left
as they are. The comparison goes to <dir>/format_check_summary.json. Re-running resumes, and
harness errors are retried. Gold answers only score the repaired answer; the check and the
repair never see them.
"""
import argparse
import json
import os
import time

from agentreplay import data
from agentreplay.agent import OllamaLLM
from agentreplay.baselines import FROZEN_TEACHER, METHODS, check_model
from agentreplay.checks import format_route
from agentreplay.diagnose import PROMPT_VERSION, format_fix
from agentreplay.replay import replay
from agentreplay.scoring import score
from scripts.run_baselines import read_rows, summarize
from scripts.run_repair import TEACHER


def finished(rows):
    """Latest row without a harness error, per (task_id, attempt)."""
    out = {}
    for r in rows:
        if r.get("harness_error") is None:
            out[(r["task_id"], r["attempt"])] = r
    return out


def load_attempt_trace(base_dir, method, task_id, attempt):
    path = os.path.join(base_dir, method, f"trace_{task_id}_a{attempt}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trace at {path}. Point --dir at the folder that has the "
                                f"{method}/ trace folder (the Drive copy).")
    with open(path) as f:
        return json.load(f)


def check_one(task, trace, teacher):
    """Format-check one failed answer; with a teacher, FINAL-repair a format-only failure and score it."""
    t0 = time.time()
    d = format_fix(task, trace, trace["final_answer"], teacher)
    fix = d["fix"] or {}
    row = {"route": d["route"], "reason": d["reason"], "problems": d["problems"],
           "repaired_answer": d["repaired_answer"], "format_ok": d["format_ok"],
           "repair_kind": fix.get("kind"),
           "teacher_prompt_tokens": fix.get("prompt_tokens", 0),
           "teacher_completion_tokens": fix.get("completion_tokens", 0),
           "teacher_calls": fix.get("llm_calls", 0), "teacher_seconds": round(time.time() - t0, 1),
           "correct_after": False}
    if d["repaired_answer"] is not None:
        new = replay(task, trace, None, repaired_answer=d["repaired_answer"])
        row["correct_after"] = score(new["final_answer"], task["gold"])[0]
    return row


def run_checks(method, base_dir, tasks_by_id, teacher, extra=None, log=print, max_errors_in_a_row=3):
    """One row per failed attempt of `method` in <base_dir>/<method>_format_check.jsonl (resumable)."""
    attempts = finished(read_rows(os.path.join(base_dir, f"{method}.jsonl")))
    out_path = os.path.join(base_dir, f"{method}_format_check.jsonl")
    done = set(finished(read_rows(out_path)))
    todo = [(key, r) for key, r in sorted(attempts.items()) if not r["correct"] and key not in done]
    log(f"{method}: {sum(not r['correct'] for r in attempts.values())} failed attempts; "
        f"{len(todo)} to check, {len(done)} already done")
    errors_in_a_row = 0
    for i, ((task_id, attempt), r) in enumerate(todo, 1):
        if errors_in_a_row >= max_errors_in_a_row:
            log(f"Stopping: {errors_in_a_row} harness errors in a row (is Ollama still running?). "
                "Rerun the same command to resume.")
            break
        row = {"task_id": task_id, "attempt": attempt, "method": method, **(extra or {})}
        try:
            row.update(check_one(tasks_by_id[task_id], load_attempt_trace(base_dir, method, task_id, attempt),
                                 teacher))
            row["harness_error"] = None
            errors_in_a_row = 0
            log(f"[{i}/{len(todo)}] task {task_id:>3} attempt {attempt}: {row['reason']:<16}"
                + (f" -> repaired, {'correct' if row['correct_after'] else 'still wrong'}"
                   if row["repaired_answer"] is not None else ""))
        except FileNotFoundError:
            raise
        except Exception as e:  # retried on the next run
            errors_in_a_row += 1
            row.update(harness_error=repr(e)[:500])
            log(f"[{i}/{len(todo)}] task {task_id} attempt {attempt}: harness error {e!r}")
        row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def with_format_check(attempt_rows, check_rows):
    """The attempt rows as they would be with the format check: an attempt counts as correct if it
    was, or if its FINAL-repaired answer is; the teacher's tokens, calls and seconds are added to its
    cost (rows checked before teacher_seconds was recorded add no seconds).
    Also returns how many failed attempts have no check row yet."""
    checks = finished(check_rows)
    rows, unchecked = [], 0
    for key, r in sorted(finished(attempt_rows).items()):
        c = checks.get(key)
        if not r["correct"] and c is None:
            unchecked += 1
        c = c or {}
        added_p, added_c = c.get("teacher_prompt_tokens", 0), c.get("teacher_completion_tokens", 0)
        rows.append({**r, "correct": bool(r["correct"] or c.get("correct_after")),
                     "tokens": r["tokens"] + added_p + added_c,
                     "completion_tokens": r["completion_tokens"] + added_c,
                     "llm_calls": r["llm_calls"] + c.get("teacher_calls", 0),
                     "seconds": round(r["seconds"] + c.get("teacher_seconds", 0), 1)})
    return rows, unchecked


def compare(base_dir, methods):
    """Each method's summary without and with the format check, plus what the check did."""
    out = {}
    for method in methods:
        attempt_rows = read_rows(os.path.join(base_dir, f"{method}.jsonl"))
        check_rows = read_rows(os.path.join(base_dir, f"{method}_format_check.jsonl"))
        rows_with, unchecked = with_format_check(attempt_rows, check_rows)
        checks = list(finished(check_rows).values())
        out[method] = {
            "without_format_check": summarize(attempt_rows),
            "with_format_check": summarize(rows_with),
            "format_check": {
                "failed_attempts_checked": len(checks),
                "failed_attempts_unchecked": unchecked,
                "routed_to_final_repair": sum(c["route"] == "format_check" for c in checks),
                "routing_reasons": {k: sum(c["reason"] == k for c in checks)
                                    for k in ("format_only", "not_format_only", "well_formed", "no_answer")},
                "repaired_answer_passes_format": sum(bool(c.get("format_ok")) for c in checks),
                "recovered_by_format_check": sum(bool(c.get("correct_after")) for c in checks),
                "teacher_tokens": sum(c.get("teacher_prompt_tokens", 0) + c.get("teacher_completion_tokens", 0)
                                      for c in checks),
            },
        }
    return out


def table(result):
    """A plain-text comparison: recovery and tokens per attempt, without -> with the format check."""
    lines = [f"{'method':<16} {'attempt 1':>17} {'mean single':>17} {'within 3':>17} {'tokens/attempt':>19}"]
    for method, r in result.items():
        a, b = r["without_format_check"], r["with_format_check"]

        def pair(x, y):
            return f"{x if x is not None else '-'} -> {y if y is not None else '-'}"
        lines.append(f"{method:<16} {pair(a['recovery_attempt_1'], b['recovery_attempt_1']):>17} "
                     f"{pair(a['mean_single_attempt_recovery'], b['mean_single_attempt_recovery']):>17} "
                     f"{pair(a['recovery_within_k'].get(3), b['recovery_within_k'].get(3)):>17} "
                     f"{pair(a['mean_cost_per_attempt']['tokens'], b['mean_cost_per_attempt']['tokens']):>19}")
        f = r["format_check"]
        if f["failed_attempts_unchecked"]:
            lines.append(f"{'':<16} ({f['failed_attempts_unchecked']} failed attempts not checked yet; "
                         "'with' numbers are incomplete)")
    return "\n".join(lines)


def outside_split(rows, tasks_by_id, split):
    """Task IDs in `rows` that are not in `split`."""
    return sorted({r["task_id"] for r in rows if data.split_of(tasks_by_id[r["task_id"]]["file_name"]) != split})


def routing_counts(base_dir, method, tasks_by_id):
    """How the format check would route each failed attempt (no model calls)."""
    counts = {}
    for (task_id, attempt), r in sorted(finished(read_rows(os.path.join(base_dir, f"{method}.jsonl"))).items()):
        if r["correct"]:
            continue
        trace = load_attempt_trace(base_dir, method, task_id, attempt)
        reason = format_route(tasks_by_id[task_id], trace, trace["final_answer"])["reason"]
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="baselines folder with <method>.jsonl and <method>/ traces")
    ap.add_argument("--methods", nargs="+", default=None, choices=METHODS,
                    help="default: every baseline with a <method>.jsonl in --dir")
    ap.add_argument("--teacher", default=TEACHER["model"])
    ap.add_argument("--teacher_ctx", type=int, default=TEACHER["num_ctx"])
    ap.add_argument("--expected_id", default=FROZEN_TEACHER["id"], help="frozen ID of the teacher")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--routing_only", action="store_true", help="only count routing decisions; no model calls")
    ap.add_argument("--split", default="dev", choices=("dev", "heldout"),
                    help="the split the baselines ran on; held-out only when asked for explicitly")
    args = ap.parse_args()

    methods = args.methods or [m for m in METHODS if os.path.exists(os.path.join(args.dir, f"{m}.jsonl"))]
    if not methods:
        raise SystemExit(f"No baseline rows (<method>.jsonl) in {args.dir}.")
    qs = data.load(data.download())
    tasks_by_id = {q["id"]: q for q in qs}
    for method in methods:
        wrong = outside_split(read_rows(os.path.join(args.dir, f"{method}.jsonl")), tasks_by_id, args.split)
        if wrong:
            raise SystemExit(f"{method} has tasks outside the {args.split} split {wrong}; check --dir and --split.")

    if args.routing_only:
        for method in methods:
            print(f"{method}: routing of failed attempts {routing_counts(args.dir, method, tasks_by_id)}")
        return

    digest, version = check_model(args.teacher, args.expected_id, args.host)
    print(f"Teacher {args.teacher} ID {digest[:12]} (frozen ID matches), num_ctx {args.teacher_ctx}, "
          f"Ollama {version}, prompts {PROMPT_VERSION}")
    teacher = OllamaLLM(model=args.teacher, host=args.host, num_ctx=args.teacher_ctx)  # temperature 0, as in run_repair
    extra = {"split": args.split, "teacher": args.teacher, "teacher_digest": digest, "teacher_ctx": args.teacher_ctx,
             "ollama_version": version, "prompt_version": PROMPT_VERSION}
    for method in methods:
        run_checks(method, args.dir, tasks_by_id, teacher, extra)

    result = compare(args.dir, methods)
    with open(os.path.join(args.dir, "format_check_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("\nWithout -> with the format check (recovery as a share of the failed tasks):")
    print(table(result))
    print(f"\nSummary: {os.path.join(args.dir, 'format_check_summary.json')}")


if __name__ == "__main__":
    main()
