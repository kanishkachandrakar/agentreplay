"""RQ1 baselines on the pilot's failed dev runs: restart, and error-only retry.

Usage (from the repo root, with Ollama running and qwen3:8b pulled):
    python -m scripts.run_baselines --method restart --attempts 5
    python -m scripts.run_baselines --method error_only --attempts 3 --traces_dir <folder with trace_*.json>
    python -m scripts.run_baselines --method teacher_restart --attempts 3      (needs qwen3:14b pulled)
    python -m scripts.run_baselines --split heldout --method restart --attempts 3 --out <folder>

--split defaults to dev; the held-out failures (from results/heldout/qwen3-8b_heldout) only run with an
explicit --split heldout. error_only then needs --traces_dir pointing at the held-out traces.

Each attempt appends one JSON row to <out>/<method>.jsonl and saves its full trace to
<out>/<method>/trace_<id>_a<attempt>.json. Attempts run attempt-major (every task's attempt 1,
then every task's attempt 2, ...), so a run cut short still has attempt 1 for all tasks.
Re-running the same command resumes; raising --attempts later only adds the new attempts.
The seed of attempt a is a (the original pilot run is seed 0 at temperature 0).
"""
import argparse
import json
import os
import time

from agentreplay import data
from agentreplay.baselines import (METHOD_MODELS, METHODS, RETRY_SAMPLING, check_model,
                                   run_baseline, sampling_llm)
from agentreplay.scoring import score
from scripts.run_pilot import failure_type

PILOT_DIR = os.path.join("results", "pilot", "qwen3-8b_20261106-0703")
HELDOUT_DIR = os.path.join("results", "heldout", "qwen3-8b_heldout")
RUNS = {"dev": PILOT_DIR, "heldout": HELDOUT_DIR}  # the worker run whose failures each split's baselines retry
SPLIT_NAMES = {"dev": "dev", "heldout": "held-out"}


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select_failed_tasks(summary, questions, split="dev"):
    """Failed tasks of a worker run, in run order. Refuses any task outside `split` (dev unless asked)."""
    by_id = {q["id"]: q for q in questions}
    tasks, orig = [], {}
    for t in summary["per_task"]:
        if t["correct"]:
            continue
        q = by_id[t["task_id"]]
        actual = data.split_of(q["file_name"])
        if actual != split:
            raise ValueError(f"Task {q['id']} is in the {SPLIT_NAMES[actual]} split, not {SPLIT_NAMES[split]}"
                             + ("; baselines are tuned on dev only." if split == "dev" else "; check --pilot_dir."))
        tasks.append(q)
        orig[q["id"]] = t["failure_type"]
    return tasks, orig


def load_failed_traces(traces_dir, tasks, model):
    traces, missing = {}, []
    for task in tasks:
        path = os.path.join(traces_dir, f"trace_{task['id']}.json")
        if not os.path.exists(path):
            missing.append(task["id"])
            continue
        with open(path) as f:
            trace = json.load(f)
        if trace.get("model") != model:
            raise ValueError(f"{path} was made by {trace.get('model')}, not {model}.")
        traces[task["id"]] = trace
    if missing:
        raise FileNotFoundError(f"No pilot traces in {traces_dir} for tasks {missing}. "
                                "Point --traces_dir at the Drive folder with trace_<id>.json files.")
    return traces


def run_attempts(method, tasks, attempts, make_llm, out_dir, failed_traces=None, orig_types=None,
                 max_steps=8, timeout=60, extra=None, log=print, max_errors_in_a_row=3):
    """Run up to `attempts` tries per task, skipping (task, attempt) pairs already done."""
    os.makedirs(os.path.join(out_dir, method), exist_ok=True)
    rows_path = os.path.join(out_dir, f"{method}.jsonl")
    done = {(r["task_id"], r["attempt"]) for r in read_rows(rows_path) if r.get("harness_error") is None}
    todo = [(a, t) for a in range(1, attempts + 1) for t in tasks if (t["id"], a) not in done]
    log(f"{method}: {len(tasks)} tasks x {attempts} attempts; {len(todo)} to run, {len(done)} already done")
    errors_in_a_row = 0
    for i, (attempt, task) in enumerate(todo, 1):
        if errors_in_a_row >= max_errors_in_a_row:
            log(f"Stopping: {errors_in_a_row} harness errors in a row (is Ollama still running?). "
                "Fix it and rerun the same command to resume.")
            break
        row = {"task_id": task["id"], "level": task["level"],
               "orig_failure_type": (orig_types or {}).get(task["id"]),
               "method": method, "attempt": attempt, "seed": attempt, **(extra or {})}
        try:
            trace = run_baseline(method, task, make_llm(attempt), (failed_traces or {}).get(task["id"]),
                                 max_steps=max_steps, timeout=timeout)
        except Exception as e:  # keep going; the pair is retried on the next run
            errors_in_a_row += 1
            row.update(correct=None, harness_error=repr(e)[:500])
            log(f"[{i}/{len(todo)}] task {task['id']} attempt {attempt}: harness error {e!r}")
        else:
            errors_in_a_row = 0
            correct, per, pred = score(trace["final_answer"], task["gold"])
            ftype = failure_type(trace, correct, pred)
            trace.update({"correct": correct, "per_answer": per, "predicted": pred,
                          "failure_type": ftype, "attempt": attempt, "seed": attempt})
            with open(os.path.join(out_dir, method, f"trace_{task['id']}_a{attempt}.json"), "w") as f:
                json.dump(trace, f, indent=2)
            row.update({"correct": correct, "failure_type": ftype, "stop_reason": trace["stop_reason"],
                        "final_answer": trace["final_answer"], "steps": len(trace["steps"]),
                        **trace["cost"], "tokens": trace["tokens"], "seconds": trace["seconds"],
                        "harness_error": None})
            log(f"[{i}/{len(todo)}] task {task['id']:>3} attempt {attempt} -> {ftype:<22} "
                f"{len(trace['steps'])} steps, {trace['seconds']}s")
        row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(rows_path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
    summary = summarize(read_rows(rows_path))
    with open(os.path.join(out_dir, f"{method}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(rows):
    """Recovery and cost from the rows of one method (latest finished row per task and attempt)."""
    latest = {}
    for r in rows:
        if r.get("harness_error") is None:
            latest[(r["task_id"], r["attempt"])] = r
    by_task = {}
    for (task_id, attempt), r in sorted(latest.items()):
        by_task.setdefault(task_id, {})[attempt] = r
    # Use attempts 1..k only where every task has all of them, so averages stay balanced.
    k = 0
    while by_task and all((k + 1) in a for a in by_task.values()):
        k += 1
    used = [r for a in by_task.values() for n, r in a.items() if n <= k]
    by_type = {}
    for a in by_task.values() if k else []:
        by_type.setdefault(a[1]["orig_failure_type"], []).append(any(a[n]["correct"] for n in range(1, k + 1)))
    return {
        "n_tasks": len(by_task),
        "complete_attempts": k,
        "recovery_attempt_1": _mean(a[1]["correct"] for a in by_task.values()) if k else None,
        "mean_single_attempt_recovery": _mean(r["correct"] for r in used),
        "recovery_within_k": {n: _mean(any(a[m]["correct"] for m in range(1, n + 1))
                                       for a in by_task.values()) for n in range(1, k + 1)},
        "mean_cost_per_attempt": {key: _mean(r[key] for r in used)
                                  for key in ("tokens", "completion_tokens", "llm_calls", "tool_calls",
                                              "steps", "seconds")},
        "recovery_within_k_by_orig_failure_type": {t: {"n": len(v), "recovered": sum(v)}
                                                   for t, v in sorted(by_type.items(), key=str)},
        "unresolved_harness_errors": sum(1 for r in rows if r.get("harness_error")
                                         and (r["task_id"], r["attempt"]) not in latest),
    }


def resolve_model(method, model=None, expected_id=None):
    """(model, expected ID) for a method: its frozen model unless another is named.

    Another model needs its ID passed explicitly, so no run goes unchecked.
    """
    frozen = METHOD_MODELS[method]
    model = model or frozen["model"]
    if expected_id is None and model == frozen["model"]:
        expected_id = frozen["id"]
    if expected_id is None:
        raise SystemExit(f"{model} is not the frozen model for {method}; pass --expected_id.")
    return model, expected_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--split", default="dev", choices=tuple(RUNS),
                    help="dev (default) or heldout; held-out runs only when asked for explicitly")
    ap.add_argument("--pilot_dir", default=None, help="worker run with summary.json (default: the split's run)")
    ap.add_argument("--traces_dir", default=None, help="folder with that run's trace_<id>.json (default: pilot_dir)")
    ap.add_argument("--out", default=None, help="default: results/baselines/<name of the worker run folder>")
    ap.add_argument("--model", default=None, help="default: the method's frozen model (METHOD_MODELS)")
    ap.add_argument("--expected_id", default=None, help="default: that model's frozen ID")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N failed tasks (smoke test)")
    args = ap.parse_args()
    args.model, args.expected_id = resolve_model(args.method, args.model, args.expected_id)
    args.pilot_dir = args.pilot_dir or RUNS[args.split]
    args.out = args.out or os.path.join("results", "baselines", os.path.basename(os.path.normpath(args.pilot_dir)))

    digest, version = check_model(args.model, args.expected_id, args.host)
    print(f"{args.method} ({args.split}): {args.model} ID {digest[:12]} (frozen ID matches), Ollama {version}")

    with open(os.path.join(args.pilot_dir, "summary.json")) as f:
        summary = json.load(f)
    run_split = summary["report"].get("split", "dev")  # the dev pilot's summary predates the split field
    if run_split != args.split:
        raise SystemExit(f"{args.pilot_dir} is a {run_split} run, but --split is {args.split}.")
    pilot_model = summary["report"]["model"]
    if args.method != "teacher_restart" and pilot_model != args.model:
        raise ValueError(f"Pilot used {pilot_model}, not {args.model}.")
    tasks, orig = select_failed_tasks(summary, data.load(data.download()), args.split)
    tasks = tasks[: args.limit] if args.limit else tasks
    traces = (load_failed_traces(args.traces_dir or args.pilot_dir, tasks, pilot_model)
              if args.method == "error_only" else None)

    extra = {"split": args.split, "model": args.model, "model_digest": digest, "ollama_version": version,
             "sampling": RETRY_SAMPLING, "max_steps": args.max_steps}
    result = run_attempts(args.method, tasks, args.attempts,
                          lambda seed: sampling_llm(args.model, seed, args.host), args.out,
                          failed_traces=traces, orig_types=orig, max_steps=args.max_steps, extra=extra)
    print("\n" + json.dumps(result, indent=2))
    print(f"Rows: {os.path.join(args.out, args.method + '.jsonl')}")


if __name__ == "__main__":
    main()
