"""Diagnose -> repair -> replay on the pilot's failed dev runs (single attempt, no voting).

Usage (from the repo root, with Ollama running, qwen3:14b and the frozen qwen3:8b pulled):
    python -m scripts.run_repair --traces_dir <folder with trace_*.json> --prompt forward
    python -m scripts.run_repair --traces_dir <...> --diagnose_only --diagnoser_model qwen3:8b

Runs model-major so Ollama never swaps models per trace, in three phases, each resumable:
  1. the teacher diagnoses every task      -> <out>/diagnoses.jsonl
  2. the teacher repairs every diagnosis   -> <out>/repairs.jsonl
  3. the frozen 8B worker replays (temp 0) -> <out>/replays.jsonl (one row per task), scored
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
from agentreplay.diagnose import PROMPTS, diagnose, repair, replay_kwargs
from agentreplay.replay import replay
from agentreplay.scoring import score
from scripts.run_baselines import PILOT_DIR, load_failed_traces, read_rows, select_failed_tasks
from scripts.run_pilot import failure_type

TEACHER = {"model": "qwen3:14b", "num_ctx": 16384}
SETUP_KEYS = ("diagnoser_model", "prompt")  # rows in one folder must agree on these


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
    """Refuse to mix diagnosers or prompts in one output folder."""
    for r in read_rows(path):
        for key in SETUP_KEYS:
            if key in setup and r.get(key) not in (None, setup[key]):
                raise ValueError(f"{path} has rows with {key}={r[key]!r}, not {setup[key]!r}. "
                                 "Use another --out folder.")


def run_phase(name, path, tasks, step, setup, log=print, max_errors_in_a_row=3):
    """Run step(task) -> row for every task not yet finished in `path`."""
    check_setup(path, setup)
    done = finished(path)
    todo = [t for t in tasks if t["id"] not in done]
    log(f"{name}: {len(tasks)} tasks; {len(todo)} to run, {len(tasks) - len(todo)} already done")
    errors_in_a_row = 0
    for i, task in enumerate(todo, 1):
        row ={"task_id": task["id"], "level": task["level"], **setup}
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


# ---- the three phases --------------------------------------------------------------------------

def diagnosis_step(traces, teacher, prompt):
    def step(task):
        d = diagnose(task, traces[task["id"]], teacher, prompt)
        d.pop("model"), d.pop("prompt")
        flag = " CONTEXT OVERFLOW" if d["context_overflow"] else ""
        return {**d, "n_steps": len(traces[task["id"]]["steps"]),
                "log": f"step {d['faulty_step']} ({d['category']}){flag}"}
    return step


def repair_step(traces, teacher, diagnoses):
    def step(task):
        fix = repair(task, traces[task["id"]], diagnoses[task["id"]], teacher)
        return {"fix": fix, "log": fix["kind"]}
    return step


def replay_step(traces, worker, diagnoses, repairs, orig_types, replay_dir, max_steps):
    def step(task):
        trace, d, rep = traces[task["id"]], diagnoses[task["id"]], repairs[task["id"]]
        fix = rep["fix"]
        counter = CountingLLM(worker)
        if fix["kind"] == "abstain":
            new, correct, ftype = None, False, "abstained"
        else:
            new = replay(task, trace, fix.get("step"), counter, max_steps=max_steps, **replay_kwargs(fix))
            correct, per, pred = score(new["final_answer"], task["gold"])
            ftype = failure_type(new, correct, pred)
            new.update({"correct": correct, "per_answer": per, "predicted": pred, "failure_type": ftype,
                        "diagnosis": {k: d[k] for k in ("faulty_step", "category", "reason")}})
            with open(os.path.join(replay_dir, f"trace_{task['id']}.json"), "w") as f:
                json.dump(new, f, indent=2)
        replay_tokens = counter.prompt_tokens + counter.completion_tokens
        tokens = {"diagnosis": d["prompt_tokens"] + d["completion_tokens"],
                  "repair": fix["prompt_tokens"] + fix["completion_tokens"], "replay": replay_tokens}
        calls = {"diagnosis": d["llm_calls"], "repair": fix["llm_calls"], "replay": counter.calls}
        seconds = {"diagnosis": d["seconds"], "repair": rep["seconds"]}
        return {"orig_failure_type": orig_types.get(task["id"]),
                "faulty_step": d["faulty_step"], "category": d["category"], "reason": d["reason"],
                "repair_kind": fix["kind"], "abstained": fix["kind"] == "abstain",
                "abstain_reason": fix.get("abstain"), "recovered": bool(correct), "failure_type": ftype,
                "final_answer": new["final_answer"] if new else None,
                "stop_reason": new["stop_reason"] if new else None,
                "steps": len(new["steps"]) if new else None,
                "prefix_mismatches": new.get("prefix_mismatches", []) if new else [],
                "context_overflow": d["context_overflow"] or fix["context_overflow"],
                "tokens": {**tokens, "total": sum(tokens.values())},
                "llm_calls": {**calls, "total": sum(calls.values())},
                "phase_seconds": seconds,
                "log": f"{fix['kind']:<12} -> {ftype}"}
    return step


# ---- summaries ---------------------------------------------------------------------------------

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
    """Single-attempt recovery and cost. An abstention counts as not recovered."""
    rows = list(finished_rows(rows).values())
    n = len(rows)
    rec = collections.Counter(r["repair_kind"] for r in rows if r["recovered"])
    by_cat = {}
    for r in rows:
        c = by_cat.setdefault(str(r["category"]), {"n": 0, "recovered": 0})
        c["n"] += 1
        c["recovered"] += r["recovered"]
    return {
        "n_tasks": n,
        "recovered": sum(rec.values()),
        "recovery": _mean(r["recovered"] for r in rows),
        "recovered_by_code_repair": rec["code"],
        "recovered_by_final_answer_repair": rec["final_answer"],
        "recovery_code_repairs_only": round(rec["code"] / n, 3) if n else None,
        "abstention_rate": _mean(r["abstained"] for r in rows),
        "repair_kinds": dict(collections.Counter(r["repair_kind"] for r in rows)),
        "mean_tokens": {k: _mean(r["tokens"][k] for r in rows)
                        for k in ("diagnosis", "repair", "replay", "total")},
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
        diagnose_only=False, max_steps=8, log=print):
    """All three phases (or only the first). Returns (diagnosis summary, repair summary or None)."""
    os.makedirs(os.path.join(out_dir, "replays"), exist_ok=True)
    setup = {"diagnoser_model": teacher.model, "prompt": prompt, **(setup or {})}
    paths = {k: os.path.join(out_dir, f"{k}.jsonl") for k in ("diagnoses", "repairs", "replays")}

    ok = run_phase("diagnose", paths["diagnoses"], tasks, diagnosis_step(traces, teacher, prompt), setup, log)
    d_summary = summarize_diagnoses(read_rows(paths["diagnoses"]))
    with open(os.path.join(out_dir, "diagnoses_summary.json"), "w") as f:
        json.dump(d_summary, f, indent=2)
    if diagnose_only or not ok:
        return d_summary, None

    diagnoses = finished(paths["diagnoses"])
    ready = [t for t in tasks if t["id"] in diagnoses]
    ok = run_phase("repair", paths["repairs"], ready, repair_step(traces, teacher, diagnoses), setup, log)
    if not ok:
        return d_summary, None

    repairs = finished(paths["repairs"])
    ready = [t for t in ready if t["id"] in repairs]
    run_phase("replay", paths["replays"], ready,
              replay_step(traces, worker, diagnoses, repairs, orig_types or {},
                          os.path.join(out_dir, "replays"), max_steps), setup, log)
    summary = summarize(read_rows(paths["replays"]))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return d_summary, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_dir", default=PILOT_DIR, help="folder with the pilot summary.json")
    ap.add_argument("--traces_dir", default=None, help="folder with pilot trace_<id>.json (default: pilot_dir)")
    ap.add_argument("--out", default=None,
                    help="default: results/repair/<pilot run>/<diagnoser>_<prompt>")
    ap.add_argument("--diagnoser_model", default=TEACHER["model"])
    ap.add_argument("--diagnoser_ctx", type=int, default=TEACHER["num_ctx"])
    ap.add_argument("--prompt", default="forward", choices=tuple(PROMPTS))
    ap.add_argument("--worker_model", default=FROZEN_WORKER["model"])
    ap.add_argument("--expected_id", default=FROZEN_WORKER["id"], help="frozen ID of the worker")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N failed tasks (smoke test)")
    ap.add_argument("--diagnose_only", action="store_true", help="only write diagnoses.jsonl")
    args = ap.parse_args()

    out = args.out or os.path.join("results", "repair", os.path.basename(args.pilot_dir.rstrip("/")),
                                   f"{args.diagnoser_model.replace(':', '-')}_{args.prompt}")
    t_digest, version = check_model(args.diagnoser_model, None, args.host)
    print(f"Diagnoser {args.diagnoser_model} ID {t_digest[:12]}, num_ctx {args.diagnoser_ctx}, Ollama {version}")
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
                               args.diagnose_only, args.max_steps)
    print("\nDiagnoses:\n" + json.dumps(d_summary, indent=2))
    if r_summary:
        print("\nRepair + replay:\n" + json.dumps(r_summary, indent=2))
        print(f"\nSingle-attempt recovery: {r_summary['recovered']}/{r_summary['n_tasks']} "
              f"({r_summary['recovery']}); code repairs {r_summary['recovered_by_code_repair']}, "
              f"format-only FINAL repairs {r_summary['recovered_by_final_answer_repair']}; "
              f"abstention rate {r_summary['abstention_rate']}; "
              f"mean tokens {r_summary['mean_tokens']['total']}")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
