"""The LangGraph repair loop over a whole split, phase by phase (evaluation on a T4).

Usage (from the repo root, with Ollama running, qwen3:14b and the frozen qwen3:8b pulled):
    python -m scripts.run_graph --mode oracle --attempt_cap 1 --traces_dir <pilot traces>
    python -m scripts.run_graph --mode harm --attempt_cap 3 --traces_dir <pilot traces>
    python -m scripts.run_graph --mode oracle --attempt_cap 3 --extend_from results/graph/dev_oracle_cap1 --traces_dir <...>
    python -m scripts.run_graph --split heldout --mode oracle --attempt_cap 1 --traces_dir <held-out traces>
    python -m scripts.run_graph --split heldout --mode harm --attempt_cap 1 --harm_sample 50 --traces_dir <...>
    python -m scripts.run_graph --split heldout --mode oracle --attempt_cap 1 --no_format_check --traces_dir <...>

--split defaults to dev; the held-out split only runs with an explicit --split heldout.
oracle mode runs on the run's scorer-marked failures, harm mode on every task.
--attempt_cap 1 gives the primary metric, 3 the upper bound.
--extend_from <cap-1 output> (with --attempt_cap 3) copies that run's finished states and runs only
attempts 2-3 for the tasks attempt 1 did not end: attempt 1 is the teacher at temperature 0, so
running it again would repeat the cap-1 run. The cap-1 run must have the same settings and
model IDs; it is recorded as extend_from in run_config.json.
--harm_sample N (harm mode only) runs every failed task plus N correct tasks drawn with a fixed
seed (--harm_seed, default 0); the seed and the chosen IDs are recorded in run_config.json.
--no_format_check (oracle mode only; the ablation) turns the answer-format check off (graph.py's
format_check=False); the default output folder gets the suffix _nofmt.

The control flow is agentreplay/graph.py's (the same node functions and the same routing), but
run across tasks one phase at a time so Ollama does not swap models per task: diagnoser 1 on
every task, then diagnoser 2, then diagnoser 3, then every vote, then every repair, every
replay and every check of an attempt, and so on until every task reaches the end.
Each task's state is saved to <out>/states/task_<id>.json after every node, so re-running the
same command resumes; a harness error leaves the task where it was, to retry on the next run.
At the end: <out>/outcomes.jsonl (one row per finished task) and <out>/summary.json.
"""
import argparse
import collections
import json
import os
import random

from agentreplay import data, graph as g
from agentreplay.agent import OllamaLLM
from agentreplay.baselines import FROZEN_TEACHER, FROZEN_WORKER, check_model
from agentreplay.diagnose import HARM_PROMPT_VERSION, PROMPT_VERSION
from scripts.run_baselines import PILOT_DIR, load_failed_traces
from scripts.run_pilot import write_json

RUNS = {"dev": PILOT_DIR, "heldout": os.path.join("results", "heldout", "qwen3-8b_heldout")}
DIAGNOSERS = (("qwen3:14b", "forward"), ("qwen3:14b", "backward"), ("qwen3:8b", "forward"))
PHASES = ("vote", "repair", "replay", "check")
CONFIG_KEYS = ("mode", "attempt_cap", "split", "prompt_version", "diagnosers", "teacher_model", "worker_model",
               "max_steps", "harm_sample", "harm_seed", "harm_sample_ids", "extend_from", "format_check")
# A cap-1 run that a cap-3 run extends must agree on these (attempt_cap and extend_from aside).
EXTEND_KEYS = ("mode", "split", "prompt_version", "diagnosers", "teacher_model", "teacher_digest", "worker_model",
               "worker_digest", "max_steps", "harm_sample", "harm_seed", "harm_sample_ids", "format_check")
# run_config.json files written before a key existed are read with its default.
CONFIG_DEFAULTS = {"format_check": True}
NOT_SAVED = ("task", "trace")  # reattached from the inputs on resume


class Stop(Exception):
    pass


def select_tasks(summary, questions, split, mode):
    """The run's tasks, in run order: failures only (oracle) or all (harm). Refuses other splits."""
    by_id = {q["id"]: q for q in questions}
    tasks = []
    for t in summary["per_task"]:
        q = by_id[t["task_id"]]
        if data.split_of(q["file_name"]) != split:
            raise ValueError(f"Task {q['id']} is not in the {split} split.")
        if mode == "harm" or not t["correct"]:
            tasks.append(q)
    return tasks


def sample_harm_tasks(tasks, summary, n, seed=0):
    """Every failed task plus n correct ones drawn with random.Random(seed), in run order.

    Returns (tasks, sorted IDs of the sampled correct tasks). The draw depends only on the seed and
    the set of correct task IDs (sorted first), not on their order in the run.
    """
    correct = {t["task_id"] for t in summary["per_task"] if t["correct"]}
    pool = sorted(t["id"] for t in tasks if t["id"] in correct)
    if n < 0 or n > len(pool):
        raise ValueError(f"--harm_sample {n}: the run has {len(pool)} correct tasks.")
    chosen = set(random.Random(seed).sample(pool, n))
    return [t for t in tasks if t["id"] not in correct or t["id"] in chosen], sorted(chosen)


def _config_diff(old, new, keys):
    get = (lambda c, k: c.get(k, CONFIG_DEFAULTS.get(k)))
    return {k: (get(old, k), get(new, k)) for k in keys if get(old, k) != get(new, k)}


def check_config(out_dir, config):
    path = os.path.join(out_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        diff = _config_diff(old, config, CONFIG_KEYS)
        if diff:
            raise SystemExit(f"{out_dir} was made with different settings {diff}; use another --out.")
    else:
        write_json(path, config)


def _state_path(out_dir, tid):
    return os.path.join(out_dir, "states", f"task_{tid}.json")


def load_state(out_dir, task, trace, mode, attempt_cap, n_diagnosers, format_check=True):
    path = _state_path(out_dir, task["id"])
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
    else:
        state = {**g.initial_state(task, trace, mode, attempt_cap, n_diagnosers, format_check), "next": "diagnose"}
    state.update(task=task, trace=trace)
    return state


def save_state(out_dir, state):
    write_json(_state_path(out_dir, state["task"]["id"]), {k: v for k, v in state.items() if k not in NOT_SAVED})


def extend_config(src_dir, config):
    """Refuse a cap-1 run with other settings. Returns its Ollama version (warned about if it differs)."""
    path = os.path.join(src_dir, "run_config.json")
    if not os.path.exists(path):
        raise SystemExit(f"--extend_from {src_dir}: no run_config.json there.")
    with open(path) as f:
        old = json.load(f)
    if old.get("attempt_cap") != 1:
        raise SystemExit(f"--extend_from {src_dir}: that run has attempt_cap {old.get('attempt_cap')}, not 1.")
    diff = _config_diff(old, config, EXTEND_KEYS)
    if diff:
        raise SystemExit(f"--extend_from {src_dir} was made with different settings {diff}.")
    return old.get("ollama_version")


def extend_states(src_dir, out_dir, tasks, attempt_cap):
    """Copy each task's finished cap-1 state into out_dir as the start of a cap-`attempt_cap` run.

    A task attempt 1 did not end (status cap_reached) goes on to attempt 2 at the repair node,
    exactly where the cap-`attempt_cap` graph would be after attempt 1's check. Recovered,
    answered and abstained tasks are copied as finished. Tasks that already have a state in
    out_dir (a resumed run) are left alone. Returns {"copied": n, "continued": n, "kept": n}.
    """
    counts = collections.Counter()
    for t in tasks:
        dst = _state_path(out_dir, t["id"])
        if os.path.exists(dst):
            counts["kept"] += 1
            continue
        src = _state_path(src_dir, t["id"])
        if not os.path.exists(src):
            raise SystemExit(f"--extend_from {src_dir}: no state for task {t['id']}; finish the cap-1 run first.")
        with open(src) as f:
            state = json.load(f)
        if state.get("next") != g.END or state.get("attempt_cap") != 1:
            raise SystemExit(f"--extend_from {src_dir}: task {t['id']} is not finished at attempt cap 1.")
        state["attempt_cap"] = attempt_cap
        if state["status"] == "cap_reached" and attempt_cap > state["attempt"]:
            state.update(status="running", attempt=state["attempt"] + 1, next="repair")
            counts["continued"] += 1
        counts["copied"] += 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        write_json(dst, state)
    return dict(counts)


def make_models(host, teacher_model=FROZEN_TEACHER["model"], worker_model=FROZEN_WORKER["model"], max_steps=8,
                on_step=None):
    """The Ollama models for the loop: the three DIAGNOSERS, the teacher per attempt, the frozen worker."""
    llms = {m: OllamaLLM(model=m, host=host, num_ctx=g.TEACHER_CTX) for m, _ in DIAGNOSERS}
    return g.Models(diagnosers=[(llms[m], p) for m, p in DIAGNOSERS],
                    teacher=lambda n: g.teacher_llm(teacher_model, n, host),
                    worker=OllamaLLM(model=worker_model, host=host),  # temperature 0, seed 0
                    max_steps=max_steps, on_step=on_step)


def run_batch(tasks, traces, models, mode, attempt_cap, out_dir, log=print, max_errors_in_a_row=3,
              format_check=True):
    """Every task through the loop, phase by phase. Returns {task id: state}."""
    os.makedirs(os.path.join(out_dir, "states"), exist_ok=True)
    n_diag = len(models.diagnosers)
    states = {t["id"]: load_state(out_dir, t, traces[t["id"]], mode, attempt_cap, n_diag, format_check)
              for t in tasks}
    order = [t["id"] for t in tasks]
    skipped, errors = set(), [0]

    def apply(label, tid, fn, node=None):
        state = states[tid]
        try:
            update = fn(state)
        except Exception as e:  # keep going; the task is retried on the next run
            skipped.add(tid)
            errors[0] += 1
            log(f"  {label} task {tid}: harness error {e!r}")
            if errors[0] >= max_errors_in_a_row:
                raise Stop(f"{errors[0]} harness errors in a row (is Ollama still running?). "
                           "Fix it and rerun the same command to resume.")
            return
        errors[0] = 0
        state.update(update)
        if node is not None:
            state["next"] = g.next_node(node, state)
        save_state(out_dir, state)

    try:
        for i, (llm, prompt) in enumerate(models.diagnosers):
            todo = [t for t in order if states[t]["next"] == "diagnose" and states[t]["diagnoses"][i] is None
                    and t not in skipped]
            log(f"diagnose {i + 1}/{n_diag} ({llm.model}, {prompt}): {len(todo)} to run")
            for tid in todo:
                apply(f"diagnose {i + 1}", tid, lambda s, i=i: g.diagnose_one(s, i, models))
        for tid in order:
            s = states[tid]
            if s["next"] == "diagnose" and all(d is not None for d in s["diagnoses"]):
                s["next"] = g.next_node("diagnose", s)
                save_state(out_dir, s)

        while True:
            ran = False
            for node in PHASES:
                todo = [t for t in order if states[t]["next"] == node and t not in skipped]
                if not todo:
                    continue
                kinds = collections.Counter(
                    "format fix" if states[t]["format_fix_pending"] else f"attempt {states[t]['attempt']}"
                    for t in todo) if node != "vote" else {}
                log(f"{node}: {len(todo)} tasks" + (f" ({dict(sorted(kinds.items()))})" if kinds else ""))
                for tid in todo:
                    apply(node, tid, lambda s, node=node: g.NODES[node](s, models), node)
                ran = True
            if not ran:
                break
    except Stop as e:
        log(f"Stopping: {e}")

    left = [t for t in order if states[t]["next"] != g.END]
    if left:
        log(f"{len(left)} tasks not finished (rerun the same command to resume): {left}")
    return states


PHASE_KEYS = ("diagnosis", "repair", "replay", "total")


def summarize(rows, mode):
    n = len(rows)
    mean = (lambda xs: round(sum(xs) / len(xs), 3) if xs else None)
    out = {"n_tasks": n, "mode": mode, "statuses": dict(collections.Counter(r["status"] for r in rows)),
           "abstention_rate": mean([r["status"] == "abstained" for r in rows]),
           "repaired": sum(r["repaired"] for r in rows),
           "mean_attempts": mean([r["n_attempts"] for r in rows]),
           "mean_tokens": {k: mean([r["tokens"][k] for r in rows]) for k in PHASE_KEYS},
           "mean_llm_calls": {k: mean([r["llm_calls"][k] for r in rows if "llm_calls" in r]) for k in PHASE_KEYS},
           # per-task wall clock: the model-calling nodes' times; tasks without times are left out
           "mean_seconds": {k: mean([r["seconds"][k] for r in rows if (r.get("seconds") or {}).get(k) is not None])
                            for k in PHASE_KEYS},
           "mean_tool_calls": mean([r["tool_calls"] for r in rows if "tool_calls" in r])}
    if mode == "oracle":
        at = collections.Counter(r["recovered_at_attempt"] for r in rows if r["recovered"])
        rec = [r for r in rows if r["recovered"]]
        out.update({
            "recovered": len(rec), "recovery": mean([r["recovered"] for r in rows]),
            "recovered_by_attempt_1": at[1],  # the primary metric (equals recovered when attempt_cap is 1)
            "recovered_at_attempt": {str(k): at[k] for k in sorted(at)},
            "recovered_by_code_repair": sum(r["bucket"] == "code" for r in rec),
            "recovered_by_final_answer_repair": sum(r["bucket"] == "final_answer" for r in rec),
            "recovered_task_ids": sorted(r["task_id"] for r in rec)})
    else:
        eff = collections.Counter(r["effect"] for r in rows)
        out.update({
            "correct_before": sum(r["correct_before"] for r in rows),
            "correct_after": sum(r["correct_after"] for r in rows),
            "fixed": eff["fixed"], "broken": eff["broken"], "unchanged": eff["unchanged"],
            "net": eff["fixed"] - eff["broken"],
            "repaired_correct_runs": sum(r["repaired"] and r["correct_before"] for r in rows),
            "repaired_failed_runs": sum(r["repaired"] and not r["correct_before"] for r in rows),
            "fixed_task_ids": sorted(r["task_id"] for r in rows if r["effect"] == "fixed"),
            "broken_task_ids": sorted(r["task_id"] for r in rows if r["effect"] == "broken")})
    return out


def write_results(tasks, states, mode, out_dir):
    """outcomes.jsonl and summary.json over the finished tasks. Harm mode is scored here, after the loop."""
    rows = []
    for t in tasks:
        s = states[t["id"]]
        if s["next"] != g.END:
            continue
        row = g.outcome(s)
        if mode == "harm":
            row.update(g.harm_effect(t, s))
        rows.append(row)
    with open(os.path.join(out_dir, "outcomes.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary = {**summarize(rows, mode), "n_planned": len(tasks),
               "prompt_version": PROMPT_VERSION if mode == "oracle" else HARM_PROMPT_VERSION,
               "format_check": all(states[t["id"]].get("format_check", True) for t in tasks)}
    write_json(os.path.join(out_dir, "summary.json"), summary)
    return rows, summary


def vote_is_ready(vote):
    try:
        vote([{"faulty_step": 1}, {"faulty_step": 1}, {"faulty_step": 1}])
    except NotImplementedError:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=tuple(RUNS),
                    help="dev (default) or heldout; held-out runs only when asked for explicitly")
    ap.add_argument("--mode", default="oracle", choices=("oracle", "harm"))
    ap.add_argument("--attempt_cap", type=int, default=1, choices=(1, 3), help="1: primary metric; 3: upper bound")
    ap.add_argument("--run_dir", default=None, help="worker run with summary.json (default: the split's run)")
    ap.add_argument("--traces_dir", default=None, help="folder with trace_<id>.json (default: run_dir)")
    ap.add_argument("--out", default=None, help="default: results/graph/<split>_<mode>_cap<attempt_cap>")
    ap.add_argument("--teacher_model", default=FROZEN_TEACHER["model"])
    ap.add_argument("--worker_model", default=FROZEN_WORKER["model"])
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--max_steps", type=int, default=8)
    ap.add_argument("--harm_sample", type=int, default=None,
                    help="harm mode only: every failed task plus N correct tasks drawn with --harm_seed")
    ap.add_argument("--harm_seed", type=int, default=0, help="seed for --harm_sample (default 0)")
    ap.add_argument("--extend_from", default=None,
                    help="with --attempt_cap 3: a finished cap-1 output folder; reuse its attempt 1, run attempts 2-3")
    ap.add_argument("--no_format_check", action="store_true",
                    help="oracle mode only: turn the answer-format check off (ablation); output suffix _nofmt")
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (smoke test)")
    args = ap.parse_args()
    if args.no_format_check and args.mode != "oracle":
        ap.error("--no_format_check is for --mode oracle only (harm mode's check is the format check)")
    if args.harm_sample is not None and args.mode != "harm":
        ap.error("--harm_sample is for --mode harm only")
    if args.extend_from is not None and args.attempt_cap == 1:
        ap.error("--extend_from is for --attempt_cap 3")

    if not vote_is_ready(g.Models.vote):
        raise SystemExit("agentreplay/voting.py's vote() is not implemented yet; nothing was run.")
    run_dir = args.run_dir or RUNS[args.split]
    sample = f"_sample{args.harm_sample}" if args.harm_sample is not None else ""
    sample += "_nofmt" if args.no_format_check else ""
    out = args.out or os.path.join("results", "graph", f"{args.split}_{args.mode}_cap{args.attempt_cap}{sample}")
    t_digest, version = check_model(args.teacher_model, FROZEN_TEACHER["id"] if args.teacher_model == FROZEN_TEACHER["model"] else None, args.host)
    w_digest, _ = check_model(args.worker_model, FROZEN_WORKER["id"], args.host)
    print(f"Teacher {args.teacher_model} ID {t_digest[:12]}, worker {args.worker_model} ID {w_digest[:12]} "
          f"(frozen), Ollama {version}, mode {args.mode}, attempt cap {args.attempt_cap}, split {args.split}"
          + (", format check OFF" if args.no_format_check else ""))

    with open(os.path.join(run_dir, "summary.json")) as f:
        summary = json.load(f)
    tasks = select_tasks(summary, data.load(data.download()), args.split, args.mode)
    harm_ids = None
    if args.harm_sample is not None:
        tasks, harm_ids = sample_harm_tasks(tasks, summary, args.harm_sample, args.harm_seed)
        print(f"Harm sample: {len(tasks) - len(harm_ids)} failed + {len(harm_ids)} correct tasks "
              f"(seed {args.harm_seed}): {harm_ids}")
    tasks = tasks[: args.limit] if args.limit else tasks
    traces = load_failed_traces(args.traces_dir or run_dir, tasks, summary["report"]["model"])

    os.makedirs(out, exist_ok=True)
    config = {"mode": args.mode, "attempt_cap": args.attempt_cap, "split": args.split,
              "prompt_version": PROMPT_VERSION if args.mode == "oracle" else HARM_PROMPT_VERSION,
              "diagnosers": [list(d) for d in DIAGNOSERS], "teacher_model": args.teacher_model,
              "teacher_digest": t_digest, "worker_model": args.worker_model, "worker_digest": w_digest,
              "max_steps": args.max_steps, "ollama_version": version, "run_dir": run_dir,
              "harm_sample": args.harm_sample, "harm_seed": args.harm_seed if harm_ids is not None else None,
              "harm_sample_ids": harm_ids, "extend_from": args.extend_from, "format_check": not args.no_format_check}
    if args.extend_from is not None:
        src_version = extend_config(args.extend_from, config)
        config["extend_from_ollama_version"] = src_version
        if src_version != version:
            print(f"Warning: {args.extend_from} ran on Ollama {src_version}, this run on {version}; "
                  "attempt 1 comes from that run.")
    check_config(out, config)
    if args.extend_from is not None:
        print(f"Extending {args.extend_from}: {extend_states(args.extend_from, out, tasks, args.attempt_cap)}")

    models = make_models(args.host, args.teacher_model, args.worker_model, args.max_steps)
    states = run_batch(tasks, traces, models, args.mode, args.attempt_cap, out, format_check=not args.no_format_check)
    _, result = write_results(tasks, states, args.mode, out)
    print("\n" + json.dumps(result, indent=2))
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
