"""Diagnose -> repair -> replay on the pilot's failed dev runs (single attempt, no voting).

Usage (from the repo root, with Ollama running, qwen3:14b and the frozen qwen3:8b pulled):
    python -m scripts.run_repair --traces_dir <folder with trace_*.json> --prompt forward
    python -m scripts.run_repair --traces_dir <...> --diagnose_only --diagnoser_model qwen3:8b
    python -m scripts.run_repair --traces_dir <...> --no_format_check      (ablation)

Runs model-major so Ollama never swaps models per trace, in four phases, each resumable:
  1. the teacher diagnoses every task      -> <out>/diagnoses.jsonl
  2. the teacher repairs every diagnosis   -> <out>/repairs.jsonl
     If the failed run's answer fails the deterministic format check and every value in it
     was printed (a format-only failure), the teacher does the FINAL (answer-only) repair
     instead of following the diagnosis.
  3. the frozen 8B worker replays (temp 0) -> <out>/replays.jsonl, scored
  4. the teacher fixes the format once     -> <out>/format_fixes.jsonl
     only for code repairs whose replayed answer fails the format check.
Then <out>/outcomes.jsonl (one final row per task, rewritten each run) and summary.json.
Any task that went through the format check's FINAL repair is counted in the FINAL/format
bucket, never as a code repair. --no_format_check turns phases 2's check and 4 off.
With --diagnose_only, only phase 1 runs (for the voting diagnosers).
Re-running the same command skips tasks already done in each phase; harness errors are retried.
"""
import argparse
import collections
import json
import os
import time

from agentreplay import data
from agentreplay.agent import OllamaLLM
from agentreplay.baselines import FROZEN_WORKER, CountingLLM, check_model
from agentreplay.checks import check_answer_format, format_only_failure, printed_outputs, whole_task
from agentreplay.diagnose import PROMPT_VERSION, PROMPTS, diagnose, repair, replay_kwargs
from agentreplay.replay import replay
from agentreplay.scoring import score
from scripts.run_baselines import PILOT_DIR, load_failed_traces, read_rows, select_failed_tasks
from scripts.run_pilot import failure_type

TEACHER = {"model": "qwen3:14b", "num_ctx": 16384}
# Rows in one folder must agree on these. Rows written before versioning are prompt v1.
SETUP_KEYS = ("diagnoser_model", "prompt", "prompt_version", "format_check")
SETUP_DEFAULTS = {"prompt_version": "v1"}
FORMAT_REASON = "The final answer does not follow the required format: {problems}."


def append_row(path, row):
    row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def finished(path):
    """Latest row without a harness error, per task."""
    return {r["task_id"]: r for r in read_rows(path) if r.get("harness_error") is None}


def check_setup(path, setup):
    """Refuse to mix diagnosers, prompts, prompt versions or format-check settings in one folder."""
    for r in read_rows(path):
        for key in SETUP_KEYS:
            have = r.get(key, SETUP_DEFAULTS.get(key))
            if key in setup and have not in (None, setup[key]):
                raise ValueError(f"{path} has rows with {key}={have!r}, not {setup[key]!r}. "
                                 "Use another --out folder.")


def run_phase(name, path, tasks, step, setup, log=print, max_errors_in_a_row=3):
    """Run step(task) -> row for every task not yet finished in `path`."""
    check_setup(path, setup)
    done = finished(path)
    todo = [t for t in tasks if t["id"] not in done]
    log(f"{name}: {len(tasks)} tasks; {len(todo)} to run, {len(tasks) - len(todo)} already done")
    errors_in_a_row = 0
    for i, task in enumerate(todo, 1):
        row = {"task_id": task["id"], "level": task["level"], **setup}
        t0 = time.time()
        try:
            row.update(step(task))
        except Exception as e:  # keep going; the task is retried on the next run
            errors_in_a_row += 1
            row["harness_error"] = repr(e)[:500]
            log(f"[{i}/{len(todo)}] {name} task {task['id']}: harness error {e!r}")
        else:
            errors_in_a_row = 0
            row["harness_error"] = None
            log(f"[{i}/{len(todo)}] {name} task {task['id']:>3}: {row.get('log', '')}")
        row.pop("log", None)
        row["seconds"] = round(time.time() - t0, 1)
        append_row(path, row)
        if errors_in_a_row >= max_errors_in_a_row:
            log(f"Stopping: {errors_in_a_row} harness errors in a row (is Ollama still running?). "
                "Fix it and rerun the same command to resume.")
            return False
    return True


def _format_problems(answer, task):
    """Format problems of an answer; a missing answer (the run hit the step limit) is not checked."""
    return check_answer_format(answer, task["format"]) if answer is not None else []


def _final_diagnosis(problems):
    return {"faulty_step": "FINAL", "category": "format",
            "reason": FORMAT_REASON.format(problems="; ".join(problems))}


def _scored(task, new, extra):
    correct, per, pred = score(new["final_answer"], task["gold"])
    ftype = failure_type(new, correct, pred)
    new.update({"correct": correct, "per_answer": per, "predicted": pred, "failure_type": ftype, **extra})
    return correct, ftype


def _save(path, trace):
    with open(path, "w") as f:
        json.dump(trace, f, indent=2)


# ---- the four phases ---------------------------------------------------------------------------

def diagnosis_step(traces, teacher, prompt):
    def step(task):
        d = diagnose(task, traces[task["id"]], teacher, prompt)
        d.pop("model"), d.pop("prompt")
        flag = " CONTEXT OVERFLOW" if d["context_overflow"] else ""
        return {**d, "n_steps": len(traces[task["id"]]["steps"]),
                "log": f"step {d['faulty_step']} ({d['category']}){flag}"}
    return step


def repair_step(traces, teacher, diagnoses, format_check=True):
    def step(task):
        trace = traces[task["id"]]
        problems = _format_problems(trace["final_answer"], task) if format_check else []
        # Deterministic override: if only the answer line is wrong (every value was printed),
        # fix the answer line whatever the diagnosis said. Otherwise follow the diagnosis.
        format_only = bool(problems) and format_only_failure(trace["final_answer"], task["format"],
                                                             printed_outputs(trace))
        if format_only:
            fix = repair(task, trace, _final_diagnosis(problems), teacher, check_format=True)
            route = "format_check"
        else:
            fix = repair(task, trace, diagnoses[task["id"]], teacher, check_format=format_check)
            route = "diagnosis"
        return {"fix": fix, "route": route, "format_problems_before": problems, "format_only": format_only,
                "log": f"{fix['kind']} (via {route})"}
    return step


def replay_step(traces, worker, diagnoses, repairs, orig_types, replay_dir, max_steps):
    def step(task):
        trace, d, rep = traces[task["id"]], diagnoses[task["id"]], repairs[task["id"]]
        fix = rep["fix"]
        counter = CountingLLM(worker)
        new, problems_after, solved_whole = None, [], False
        if fix["kind"] == "abstain":
            correct, ftype = False, "abstained"
        else:
            new = replay(task, trace, fix.get("step"), counter, max_steps=max_steps, **replay_kwargs(fix))
            correct, ftype = _scored(task, new, {
                "diagnosis": {k: d[k] for k in ("faulty_step", "category", "reason")}, "route": rep["route"]})
            _save(os.path.join(replay_dir, f"trace_{task['id']}.json"), new)
            problems_after = _format_problems(new["final_answer"], task)
            solved_whole = fix["kind"] == "code" and whole_task(new, fix["step"])
        tokens = {"diagnosis": d["prompt_tokens"] + d["completion_tokens"],
                  "repair": fix["prompt_tokens"] + fix["completion_tokens"],
                  "replay": counter.prompt_tokens + counter.completion_tokens}
        calls = {"diagnosis": d["llm_calls"], "repair": fix["llm_calls"], "replay": counter.calls}
        seconds = {"diagnosis": d["seconds"], "repair": rep["seconds"]}
        return {"orig_failure_type": orig_types.get(task["id"]),
                "faulty_step": d["faulty_step"], "category": d["category"], "reason": d["reason"],
                "route": rep["route"], "format_problems_before": rep["format_problems_before"],
                "repair_kind": fix["kind"], "abstained": fix["kind"] == "abstain",
                "abstain_reason": fix.get("abstain"), "repair_noop": fix.get("repair_noop", False),
                "recovered": bool(correct), "failure_type": ftype,
                "final_answer": new["final_answer"] if new else None,
                "stop_reason": new["stop_reason"] if new else None,
                "steps": len(new["steps"]) if new else None,
                "prefix_mismatches": new.get("prefix_mismatches", []) if new else [],
                "whole_task": solved_whole, "format_problems_after": problems_after,
                "context_overflow": d["context_overflow"] or fix["context_overflow"],
                "tokens": {**tokens, "total": sum(tokens.values())},
                "llm_calls": {**calls, "total": sum(calls.values())},
                "phase_seconds": seconds,
                "log": f"{fix['kind']:<12} -> {ftype}"}
    return step


def needs_format_fix(row):
    """Phase 4 runs only on code repairs whose replayed answer fails the format check."""
    return row["repair_kind"] == "code" and bool(row["format_problems_after"])


def format_fix_step(replays, teacher, replay_dir):
    def step(task):
        problems = replays[task["id"]]["format_problems_after"]
        with open(os.path.join(replay_dir, f"trace_{task['id']}.json")) as f:
            replayed = json.load(f)
        fix = repair(task, replayed, _final_diagnosis(problems), teacher, check_format=True)
        row = {"problems": problems, "fix": fix, "kind": fix["kind"], "recovered": False,
               "final_answer": None, "failure_type": "abstained",
               "tokens": fix["prompt_tokens"] + fix["completion_tokens"], "llm_calls": fix["llm_calls"]}
        if fix["kind"] == "final_answer":
            new = replay(task, replayed, None, repaired_answer=fix["repaired_answer"])
            correct, ftype = _scored(task, new, {"route": "format_check_after_replay"})
            _save(os.path.join(replay_dir, f"trace_{task['id']}_format.json"), new)
            row.update(recovered=bool(correct), final_answer=new["final_answer"], failure_type=ftype)
        row["log"] = f"{fix['kind']:<12} -> {row['failure_type']}"
        return row
    return step


# ---- outcomes and summaries --------------------------------------------------------------------

def outcome(r, fmt=None):
    """The final result of one task: its replay row, updated by a format fix after replay if any.

    bucket is "code", "final_answer" or "abstain". Every task that went through the format
    check's FINAL repair (before repair or after replay) is in the "final_answer" bucket.
    """
    o = {k: v for k, v in r.items() if k != "timestamp"}
    o["final_source"] = ("format_check_before_repair" if r["route"] == "format_check" else
                         "diagnosis" if r["repair_kind"] == "final_answer" else None)
    o["bucket"] = "abstain" if r["abstained"] else r["repair_kind"]
    tokens, calls = dict(r["tokens"]), dict(r["llm_calls"])
    tokens["format_fix"] = calls["format_fix"] = 0
    if fmt is not None:
        o.update(recovered=fmt["recovered"], final_source="format_check_after_replay", bucket="final_answer",
                 format_fix_kind=fmt["kind"])
        if fmt["kind"] == "final_answer":
            o.update(final_answer=fmt["final_answer"], failure_type=fmt["failure_type"])
        tokens["format_fix"], calls["format_fix"] = fmt["tokens"], fmt["llm_calls"]
    tokens["total"] = sum(v for k, v in tokens.items() if k != "total")
    calls["total"] = sum(v for k, v in calls.items() if k != "total")
    o.update(tokens=tokens, llm_calls=calls)
    return o


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def _step_kind(s):
    return "abstain" if s is None else s if s in ("FINAL", "NONE") else "step"


def summarize_diagnoses(rows):
    rows = list(finished_rows(rows).values())
    return {"n_tasks": len(rows),
            "faulty_step_kinds": dict(collections.Counter(_step_kind(r["faulty_step"]) for r in rows)),
            "categories": dict(collections.Counter(str(r["category"]) for r in rows)),
            "abstention_rate": _mean(r["faulty_step"] is None for r in rows),
            "retried": sum(r["llm_calls"] > 1 for r in rows),
            "context_overflows": sum(r["context_overflow"] for r in rows),
            "mean_tokens": _mean(r["prompt_tokens"] + r["completion_tokens"] for r in rows)}


def summarize(rows):
    """Single-attempt recovery and cost from outcome rows. An abstention counts as not recovered.

    Rows without a bucket (replay rows, as in v1) are read with bucket = repair kind.
    """
    rows = list(finished_rows(rows).values())
    n = len(rows)
    bucket = [r.get("bucket", "abstain" if r["abstained"] else r["repair_kind"]) for r in rows]
    rec = collections.Counter(b for b, r in zip(bucket, rows) if r["recovered"])
    sources = {}
    for r in rows:
        if r.get("final_source"):
            s = sources.setdefault(r["final_source"], {"n": 0, "recovered": 0})
            s["n"] += 1
            s["recovered"] += r["recovered"]
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(str(r["category"]), {"n": 0, "recovered": 0})
        c["n"] += 1
        c["recovered"] += r["recovered"]
    phases = [k for k in ("diagnosis", "repair", "replay", "format_fix", "total") if any(k in r["tokens"] for r in rows)]
    return {
        "n_tasks": n,
        "recovered": sum(rec.values()),
        "recovery": _mean(r["recovered"] for r in rows),
        "recovered_by_code_repair": rec["code"],
        "recovered_by_final_answer_repair": rec["final_answer"],
        "recovery_code_repairs_only": round(rec["code"] / n, 3) if n else None,
        "final_answer_sources": dict(sorted(sources.items())),
        "abstention_rate": _mean(r["abstained"] for r in rows),
        "repair_kinds": dict(collections.Counter(bucket)),
        "repair_noops": sum(bool(r.get("repair_noop")) for r in rows),
        "noop_abstentions": sum("no-op" in (r.get("abstain_reason") or "") for r in rows),
        "whole_task_repairs": sum(bool(r.get("whole_task")) for r in rows),
        "whole_task_task_ids": sorted(r["task_id"] for r in rows if r.get("whole_task")),
        "mean_tokens": {k: _mean(r["tokens"].get(k, 0) for r in rows) for k in phases},
        "mean_llm_calls": _mean(r["llm_calls"]["total"] for r in rows),
        "context_overflows": sum(r["context_overflow"] for r in rows),
        "tasks_with_prefix_mismatches": sum(bool(r["prefix_mismatches"]) for r in rows),
        "by_category": dict(sorted(by_cat.items())),
        "recovered_task_ids": sorted(r["task_id"] for r in rows if r["recovered"]),
    }


def finished_rows(rows):
    return {r["task_id"]: r for r in rows if r.get("harness_error") is None}


# ---- main --------------------------------------------------------------------------------------

def run(tasks, traces, teacher, worker, prompt, out_dir, orig_types=None, setup=None,
        diagnose_only=False, max_steps=8, log=print, format_check=True):
    """All four phases (or only the first). Returns (diagnosis summary, outcome summary or None)."""
    replay_dir = os.path.join(out_dir, "replays")
    os.makedirs(replay_dir, exist_ok=True)
    setup = {"diagnoser_model": teacher.model, "prompt": prompt, "prompt_version": PROMPT_VERSION,
             "format_check": format_check, **(setup or {})}
    paths = {k: os.path.join(out_dir, f"{k}.jsonl")
             for k in ("diagnoses", "repairs", "replays", "format_fixes", "outcomes")}

    ok = run_phase("diagnose", paths["diagnoses"], tasks, diagnosis_step(traces, teacher, prompt), setup, log)
    d_summary = summarize_diagnoses(read_rows(paths["diagnoses"]))
    with open(os.path.join(out_dir, "diagnoses_summary.json"), "w") as f:
        json.dump(d_summary, f, indent=2)
    if diagnose_only or not ok:
        return d_summary, None

    diagnoses = finished(paths["diagnoses"])
    ready = [t for t in tasks if t["id"] in diagnoses]
    ok = run_phase("repair", paths["repairs"], ready,
                   repair_step(traces, teacher, diagnoses, format_check), setup, log)
    if not ok:
        return d_summary, None

    repairs = finished(paths["repairs"])
    ready = [t for t in ready if t["id"] in repairs]
    ok = run_phase("replay", paths["replays"], ready,
                   replay_step(traces, worker, diagnoses, repairs, orig_types or {}, replay_dir, max_steps),
                   setup, log)
    replays = finished(paths["replays"])
    if format_check and ok:
        todo = [t for t in ready if t["id"] in replays and needs_format_fix(replays[t["id"]])]
        run_phase("format fix", paths["format_fixes"], todo,
                  format_fix_step(replays, teacher, replay_dir), setup, log)
    fixes = finished(paths["format_fixes"]) if format_check else {}

    outcomes = [outcome(replays[t["id"]], fixes.get(t["id"])) for t in ready if t["id"] in replays
                if not (format_check and needs_format_fix(replays[t["id"]]) and t["id"] not in fixes)]
    with open(paths["outcomes"], "w") as f:
        f.writelines(json.dumps(o) + "\n" for o in outcomes)
    summary = {**summarize(outcomes), "prompt_version": PROMPT_VERSION, "format_check": format_check}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return d_summary, summary


def default_out(pilot_dir, model, prompt, diagnose_only, format_check):
    name = f"{model.replace(':', '-')}_{prompt}_{PROMPT_VERSION}"
    if not format_check and not diagnose_only:
        name += "_nofmt"
    return os.path.join("results", "repair", os.path.basename(pilot_dir.rstrip("/")), name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_dir", default=PILOT_DIR, help="folder with the pilot summary.json")
    ap.add_argument("--traces_dir", default=None, help="folder with pilot trace_<id>.json (default: pilot_dir)")
    ap.add_argument("--out", default=None,
                    help="default: results/repair/<pilot run>/<diagnoser>_<prompt>_<prompt version>")
    ap.add_argument("--diagnoser_model", default=TEACHER["model"])
    ap.add_argument("--diagnoser_ctx", type=int, default=TEACHER["num_ctx"])
    ap.add_argument("--prompt", default="forward", choices=tuple(PROMPTS))
    ap.add_argument("--worker_model", default=FROZEN_WORKER["model"])
    ap.add_argument("--expected_id", default=FROZEN_WORKER["id"], help="frozen ID of the worker")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N failed tasks (smoke test)")
    ap.add_argument("--diagnose_only", action="store_true", help="only write diagnoses.jsonl")
    ap.add_argument("--no_format_check", action="store_true",
                    help="ablation: no deterministic answer-format check before repair or after replay")
    args = ap.parse_args()
    format_check = not args.no_format_check

    out = args.out or default_out(args.pilot_dir, args.diagnoser_model, args.prompt,
                                  args.diagnose_only, format_check)
    t_digest, version = check_model(args.diagnoser_model, None, args.host)
    print(f"Diagnoser {args.diagnoser_model} ID {t_digest[:12]}, num_ctx {args.diagnoser_ctx}, "
          f"Ollama {version}, prompts {PROMPT_VERSION}, format check {'on' if format_check else 'off'}")
    setup = {"diagnoser_digest": t_digest, "diagnoser_ctx": args.diagnoser_ctx, "ollama_version": version}
    worker = None
    if not args.diagnose_only:
        w_digest, _ = check_model(args.worker_model, args.expected_id, args.host)
        print(f"Worker {args.worker_model} ID {w_digest[:12]} (frozen ID matches)")
        setup.update({"worker_model": args.worker_model, "worker_digest": w_digest, "max_steps": args.max_steps})
        worker = OllamaLLM(model=args.worker_model, host=args.host)  # temperature 0, seed 0, as in the pilot

    with open(os.path.join(args.pilot_dir, "summary.json")) as f:
        summary = json.load(f)
    tasks, orig = select_failed_tasks(summary, data.load(data.download()))
    tasks = tasks[: args.limit] if args.limit else tasks
    traces = load_failed_traces(args.traces_dir or args.pilot_dir, tasks, summary["report"]["model"])

    teacher = OllamaLLM(model=args.diagnoser_model, host=args.host, num_ctx=args.diagnoser_ctx)
    d_summary, r_summary = run(tasks, traces, teacher, worker, args.prompt, out, orig, setup,
                               args.diagnose_only, args.max_steps, format_check=format_check)
    print("\nDiagnoses:\n" + json.dumps(d_summary, indent=2))
    if r_summary:
        print("\nRepair + replay:\n" + json.dumps(r_summary, indent=2))
        print(f"\nSingle-attempt recovery: {r_summary['recovered']}/{r_summary['n_tasks']} "
              f"({r_summary['recovery']}); code repairs {r_summary['recovered_by_code_repair']}, "
              f"FINAL/format repairs {r_summary['recovered_by_final_answer_repair']} "
              f"(by source: {r_summary['final_answer_sources']}); "
              f"abstention rate {r_summary['abstention_rate']}; no-op repairs {r_summary['repair_noops']}; "
              f"whole-task repairs {r_summary['whole_task_repairs']}; "
              f"mean tokens {r_summary['mean_tokens']['total']}")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
