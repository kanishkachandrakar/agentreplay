"""Pilot: run the worker on N dev questions, save traces, and report the failure rate.

Usage (from the repo root, with Ollama running):
    python -m scripts.run_pilot --model qwen3:8b --n 50
"""
import argparse
import collections
import json
import os
import random
import time

from agentreplay import data
from agentreplay.agent import OllamaLLM, run_agent
from agentreplay.scoring import score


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/pilot")
    args = ap.parse_args()

    qs = data.load(data.download())
    dev = data.splits(qs)["dev"]
    print(f"{len(qs)} questions total; {len(dev)} in dev split; sampling {min(args.n, len(dev))}")
    random.Random(args.seed).shuffle(dev)
    dev = dev[: args.n]

    run_dir = os.path.join(args.out, f"{args.model.replace(':', '-')}_{time.strftime('%Y%m%d-%H%M')}")
    os.makedirs(run_dir, exist_ok=True)
    llm = OllamaLLM(model=args.model, seed=args.seed)

    summary, counts = [], collections.Counter()
    for i, task in enumerate(dev, 1):
        try:
            trace = run_agent(task, llm, max_steps=args.max_steps)
        except Exception as e:  # keep going if one task breaks
            print(f"[{i}] task {task['id']}: harness error {e!r}")
            continue
        correct, per, pred = score(trace["final_answer"], task["gold"])
        ftype = failure_type(trace, correct, pred)
        trace.update({"correct": correct, "per_answer": per, "predicted": pred, "failure_type": ftype})
        with open(os.path.join(run_dir, f"trace_{task['id']}.json"), "w") as f:
            json.dump(trace, f, indent=2)
        counts[ftype] += 1
        summary.append({k: trace[k] for k in ("task_id", "level", "correct", "failure_type",
                                              "stop_reason", "tokens", "seconds")} | {"steps": len(trace["steps"])})
        print(f"[{i}/{len(dev)}] task {task['id']:>3} {task['level']:<6} -> {ftype:<22} "
              f"{len(trace['steps'])} steps, {trace['seconds']}s")

    n = len(summary)
    fails = n - counts["correct"]
    report = {"model": args.model, "n": n, "failure_rate": round(fails / n, 3) if n else None,
              "failure_types": dict(counts),
              "avg_seconds": round(sum(s["seconds"] for s in summary) / n, 1) if n else None,
              "avg_steps": round(sum(s["steps"] for s in summary) / n, 2) if n else None}
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump({"report": report, "per_task": summary}, f, indent=2)
    print("\n" + json.dumps(report, indent=2))
    print(f"Traces saved to {run_dir}")


if __name__ == "__main__":
    main()
