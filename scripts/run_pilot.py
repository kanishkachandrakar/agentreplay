"""Run the worker on a split's questions, save traces, and report the failure rate.

Usage (from the repo root, with Ollama running):
    python -m scripts.run_pilot --model qwen3:8b --n 50                       (the dev pilot)
    python -m scripts.run_pilot --split heldout --run_dir <folder>            (all 180 held-out questions)

Questions are shuffled with --seed and the first --n are run (default: all in the split).
With --run_dir, re-running the same command resumes: questions that already have a
trace_<id>.json there are skipped, and summary.json is rewritten after every question, so it is
always current. A folder can't mix models, splits or settings (run_config.json records them).
The frozen worker's ID is checked before anything runs.
"""
import argparse
import collections
import json
import os
import random
import time

from agentreplay import data
from agentreplay.agent import OllamaLLM, run_agent
from agentreplay.baselines import FROZEN_WORKER, check_model
from agentreplay.scoring import score

SUMMARY_KEYS = ("task_id", "level", "correct", "failure_type", "stop_reason", "tokens", "seconds")
CONFIG_KEYS = ("model", "split", "seed", "max_steps")  # must match to resume in the same folder


def failure_type(trace, correct, pred):
    if correct:
        return "correct"
    if trace["stop_reason"] == "max_steps":
        return "no_answer(max_steps)"
    if not pred:
        return "bad_format"
    if any(s.get("error") for s in trace["steps"][-1:]):
        return "crashed_then_answered"
    return "wrong_value"


def select(questions, split, n=None, seed=0):
    """The split's questions, shuffled with `seed`, first `n` (all if n is None)."""
    chosen = list(data.splits(questions)[split])
    random.Random(seed).shuffle(chosen)
    return chosen if n is None else chosen[:n]


def summary_entry(trace):
    return {k: trace[k] for k in SUMMARY_KEYS} | {"steps": len(trace["steps"])}


def build_report(config, per_task, planned):
    counts = collections.Counter(s["failure_type"] for s in per_task)
    n = len(per_task)
    fails = n - counts["correct"]
    return {**config, "n": n, "planned": planned, "complete": n == planned,
            "failure_rate": round(fails / n, 3) if n else None, "failure_types": dict(counts),
            "avg_seconds": round(sum(s["seconds"] for s in per_task) / n, 1) if n else None,
            "avg_steps": round(sum(s["steps"] for s in per_task) / n, 2) if n else None}


def write_json(path, obj):
    """Write to a temporary file first, so an interrupted write never leaves a broken file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_config(run_dir, config):
    """Record the run's settings, or refuse to resume a folder made with different ones."""
    path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        diff = {k: (old.get(k), config[k]) for k in CONFIG_KEYS if old.get(k) != config[k]}
        if diff:
            raise SystemExit(f"{run_dir} was made with different settings {diff}; use another --run_dir.")
    else:
        write_json(path, config)


def run_split(tasks, llm, run_dir, config, max_steps=8, log=print):
    """Run every task that has no trace in run_dir yet; return the summary of all of them."""
    os.makedirs(run_dir, exist_ok=True)
    check_config(run_dir, config)
    per_task, todo = {}, []
    for task in tasks:
        path = os.path.join(run_dir, f"trace_{task['id']}.json")
        if os.path.exists(path):
            with open(path) as f:
                per_task[task["id"]] = summary_entry(json.load(f))
        else:
            todo.append(task)
    log(f"{len(tasks)} questions ({config['split']}); {len(todo)} to run, {len(per_task)} already done")

    def save():
        ordered = [per_task[t["id"]] for t in tasks if t["id"] in per_task]
        summary = {"report": build_report(config, ordered, len(tasks)), "per_task": ordered}
        write_json(os.path.join(run_dir, "summary.json"), summary)
        return summary

    harness_errors = 0
    for i, task in enumerate(todo, 1):
        try:
            trace = run_agent(task, llm, max_steps=max_steps)
        except Exception as e:  # keep going; this question is retried on the next run
            harness_errors += 1
            log(f"[{i}/{len(todo)}] task {task['id']}: harness error {e!r}")
            continue
        correct, per, pred = score(trace["final_answer"], task["gold"])
        ftype = failure_type(trace, correct, pred)
        trace.update({"correct": correct, "per_answer": per, "predicted": pred, "failure_type": ftype})
        write_json(os.path.join(run_dir, f"trace_{task['id']}.json"), trace)
        per_task[task["id"]] = summary_entry(trace)
        save()
        log(f"[{i}/{len(todo)}] task {task['id']:>3} {task['level']:<6} -> {ftype:<22} "
            f"{len(trace['steps'])} steps, {trace['seconds']}s")
    summary = save()
    if harness_errors:
        log(f"{harness_errors} questions hit a harness error; rerun the same command to retry them.")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=FROZEN_WORKER["model"])
    ap.add_argument("--expected_id", default=None,
                    help="model ID to require (default: the frozen ID for the frozen worker)")
    ap.add_argument("--split", default="dev", choices=("dev", "heldout"))
    ap.add_argument("--n", type=int, default=None, help="questions to run (default: all in the split)")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--out", default=None, help="parent folder (default: results/pilot or results/heldout)")
    ap.add_argument("--run_dir", default=None,
                    help="exact output folder; rerun with the same one to resume (default: a new timestamped folder)")
    args = ap.parse_args()

    expected = args.expected_id or (FROZEN_WORKER["id"] if args.model == FROZEN_WORKER["model"] else None)
    digest, version = check_model(args.model, expected, args.host)
    print(f"{args.model} ID {digest[:12]}" + (" (frozen ID matches)" if expected else " (ID not checked)")
          + f", Ollama {version}")

    qs = data.load(data.download())
    tasks = select(qs, args.split, args.n, args.seed)
    print(f"{len(qs)} questions total; running {len(tasks)} from the {args.split} split")
    out = args.out or os.path.join("results", "pilot" if args.split == "dev" else "heldout")
    tag = "" if args.split == "dev" else f"_{args.split}"
    run_dir = args.run_dir or os.path.join(out, f"{args.model.replace(':', '-')}{tag}_{time.strftime('%Y%m%d-%H%M')}")

    config = {"model": args.model, "model_digest": digest, "ollama_version": version, "split": args.split,
              "seed": args.seed, "max_steps": args.max_steps, "temperature": 0.0}
    llm = OllamaLLM(model=args.model, host=args.host, seed=args.seed)  # temperature 0, as in the pilot
    summary = run_split(tasks, llm, run_dir, config, max_steps=args.max_steps)
    print("\n" + json.dumps(summary["report"], indent=2))
    print(f"Traces and summary.json in {run_dir}")


if __name__ == "__main__":
    main()
