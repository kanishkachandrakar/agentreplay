"""Oracle-step ablation: repair at the human-labeled faulty step instead of the voted one.

Usage (from the repo root, with Ollama running, qwen3:14b and the frozen qwen3:8b pulled):
    python -m scripts.run_oracle_step --labels labels/dev_key.csv --traces_dir <pilot traces>
    python -m scripts.run_oracle_step --split heldout --labels labels/final.csv --traces_dir <held-out traces>

For each failed task in the label file, the diagnosis is built from the label's faulty_step and
category only, with a fixed reason (HUMAN_REASON). The label's notes and ambiguous_reason are
never passed on: they often spell out the fix. A NONE label (budget, benchmark_issue) abstains.
Everything after the diagnosis is attempt 1 of the LangGraph loop (agentreplay/graph.py),
unchanged: the frozen v3 single-attempt repair by the teacher at temperature 0, including the v3
format-check routing (a format-only failure goes to the FINAL repair whatever the label says),
the frozen worker's replay at temperature 0, one format fix if the replayed answer is malformed,
and the scorer. The label stands in for the three diagnosers and the vote, so the comparison
with results/graph/<split>_oracle_cap1 isolates the faulty-step choice.

--split defaults to dev; held-out runs only with an explicit --split heldout. Every labeled task
must be a scorer-marked failure of the split's run; failures without a label are listed and
skipped. A label file with an unlabeled row (e.g. labels/final.csv before adjudication is done)
is refused. Runs phase by phase like scripts/run_graph.py and resumes the same way.
Output: <out>/states/, <out>/outcomes.jsonl, <out>/summary.json, <out>/run_config.json
(default out: results/oracle_step/<split>).
"""
import argparse
import csv
import hashlib
import json
import os

from agentreplay import data, graph as g
from agentreplay.agent import OllamaLLM
from agentreplay.baselines import FROZEN_TEACHER, FROZEN_WORKER, check_model
from agentreplay.diagnose import PROMPT_VERSION
from scripts.agreement import read_labels
from scripts.run_baselines import load_failed_traces
from scripts.run_graph import RUNS, _state_path, run_batch, save_state, select_tasks, summarize
from scripts.run_pilot import write_json

HUMAN_REASON = "A human labeled this as the earliest faulty step."
# The only label fields that reach a model (through the repair prompt).
LABEL_FIELDS = ("faulty_step", "category")
CONFIG_KEYS = ("split", "labels_digest", "prompt_version", "teacher_model", "teacher_digest", "worker_model",
               "worker_digest", "max_steps", "format_check")


class HumanLabel:
    """Stands in for the diagnosers in g.Models; the label replaces its diagnosis, so it is never called."""
    model = "human label"

    def chat(self, messages):
        raise RuntimeError("The oracle-step run never calls a diagnoser.")


def read_label_file(path):
    """{task_id: row}, validated by scripts/agreement.py. Refuses rows with no label yet."""
    with open(path, newline="") as f:
        blank = [r["task_id"] for r in csv.DictReader(f)
                 if r.get("task_id", "").strip() and not (r.get("faulty_step") or "").strip()]
    if blank:
        raise SystemExit(f"{path}: tasks {', '.join(blank)} have no faulty_step yet; finish the labels first.")
    return read_labels(path)


def labels_digest(labels):
    """A hash of what the run uses (task, faulty_step, category), so editing a note does not block a resume."""
    rows = [[t] + [labels[t][k] for k in LABEL_FIELDS] for t in sorted(labels)]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def label_diagnosis(row):
    """A diagnosis as diagnose.diagnose returns one, from the label's faulty_step and category only."""
    step = row["faulty_step"]
    return {"faulty_step": int(step) if step.isdigit() else step, "category": row["category"],
            "reason": HUMAN_REASON, "source": "human_label",
            "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "seconds": 0.0}


def label_vote(diagnoses):
    """The label is the decision; NONE abstains."""
    step = diagnoses[0]["faulty_step"]
    decision = None if step == "NONE" else step
    return {"decision": decision, "votes": [decision], "n_agree": int(decision is not None)}


def label_models(teacher, worker, max_steps=8):
    return g.Models(diagnosers=[(HumanLabel(), "label")], teacher=teacher, worker=worker, vote=label_vote,
                    max_steps=max_steps)


def prepare_states(tasks, traces, labels, models, out_dir):
    """Write each new task's state just after the vote: the label as the one diagnosis.

    vote_node's oracle rule repairs a format-only failure even when the vote abstains; here a
    NONE label always abstains, so that rule is undone for NONE. Tasks with a saved state
    (a resumed run) are left alone.
    """
    for t in tasks:
        if os.path.exists(_state_path(out_dir, t["id"])):
            continue
        state = g.initial_state(t, traces[t["id"]], "oracle", 1, 1)
        state["diagnoses"] = [label_diagnosis(labels[t["id"]])]
        state.update(g.vote_node(state, models))
        if state["vote"]["decision"] is None:
            state.update(attempt=0, status="abstained")
        state["next"] = g.next_node("vote", state)
        save_state(out_dir, state)


def outcome(state, label):
    return {**g.outcome(state), "label_faulty_step": label["faulty_step"], "label_category": label["category"]}


def run(tasks, traces, labels, models, out_dir, log=print):
    """The oracle-step run over `tasks` (all labeled). Returns (outcome rows, summary)."""
    os.makedirs(os.path.join(out_dir, "states"), exist_ok=True)
    prepare_states(tasks, traces, labels, models, out_dir)
    states = run_batch(tasks, traces, models, "oracle", 1, out_dir, log=log)
    rows = [outcome(states[t["id"]], labels[t["id"]]) for t in tasks if states[t["id"]]["next"] == g.END]
    with open(os.path.join(out_dir, "outcomes.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary = {**summarize(rows, "oracle"), "n_planned": len(tasks), "prompt_version": PROMPT_VERSION,
               "diagnosis": "human label", "abstained_by_none_label": sum(r["label_faulty_step"] == "NONE" for r in rows)}
    write_json(os.path.join(out_dir, "summary.json"), summary)
    return rows, summary


def labeled_failures(failures, labels, split):
    """(tasks to run, in run order; failures with no label). Refuses labels for other tasks."""
    ids = {t["id"] for t in failures}
    extra = sorted(set(labels) - ids)
    if extra:
        raise SystemExit(f"Labeled tasks {extra} are not failed {split} runs; is this the {split} label file?")
    return [t for t in failures if t["id"] in labels], sorted(ids - set(labels))


def check_config(out_dir, config):
    path = os.path.join(out_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        diff = {k: (old.get(k), config.get(k)) for k in CONFIG_KEYS if old.get(k) != config.get(k)}
        if diff:
            raise SystemExit(f"{out_dir} was made with different settings {diff}; use another --out.")
    else:
        write_json(path, config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=tuple(RUNS),
                    help="dev (default) or heldout; held-out runs only when asked for explicitly")
    ap.add_argument("--labels", required=True, help="label CSV (labeling guide columns), e.g. labels/final.csv")
    ap.add_argument("--run_dir", default=None, help="worker run with summary.json (default: the split's run)")
    ap.add_argument("--traces_dir", default=None, help="folder with trace_<id>.json (default: run_dir)")
    ap.add_argument("--out", default=None, help="default: results/oracle_step/<split>")
    ap.add_argument("--teacher_model", default=FROZEN_TEACHER["model"])
    ap.add_argument("--worker_model", default=FROZEN_WORKER["model"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (smoke test)")
    args = ap.parse_args()

    labels = read_label_file(args.labels)
    run_dir = args.run_dir or RUNS[args.split]
    out = args.out or os.path.join("results", "oracle_step", args.split)
    t_digest, version = check_model(args.teacher_model, FROZEN_TEACHER["id"] if args.teacher_model == FROZEN_TEACHER["model"] else None, args.host)
    w_digest, _ = check_model(args.worker_model, FROZEN_WORKER["id"], args.host)
    print(f"Teacher {args.teacher_model} ID {t_digest[:12]}, worker {args.worker_model} ID {w_digest[:12]} "
          f"(frozen), Ollama {version}, split {args.split}, labels {args.labels} ({len(labels)} tasks)")

    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    failures = select_tasks(summary, data.load(data.download()), args.split, "oracle")
    tasks, unlabeled = labeled_failures(failures, labels, args.split)
    if unlabeled:
        print(f"Skipping {len(unlabeled)} failed tasks with no label: {unlabeled}")
    tasks = tasks[: args.limit] if args.limit else tasks
    traces = load_failed_traces(args.traces_dir or run_dir, tasks, summary["report"]["model"])

    os.makedirs(out, exist_ok=True)
    check_config(out, {"split": args.split, "labels": args.labels, "labels_digest": labels_digest(labels),
                       "diagnosis": "human label", "prompt_version": PROMPT_VERSION,
                       "teacher_model": args.teacher_model, "teacher_digest": t_digest,
                       "worker_model": args.worker_model, "worker_digest": w_digest, "max_steps": args.max_steps,
                       "ollama_version": version, "run_dir": run_dir, "format_check": True,
                       "unlabeled_failures": unlabeled})
    models = label_models(lambda n: g.teacher_llm(args.teacher_model, n, args.host),
                          OllamaLLM(model=args.worker_model, host=args.host), args.max_steps)
    _, result = run(tasks, traces, labels, models, out)
    print("\n" + json.dumps(result, indent=2))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
