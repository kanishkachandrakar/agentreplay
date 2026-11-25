"""Time the repair loop end to end on this machine, for one failed dev task (can the demo run live?).

Usage (from the repo root, with Ollama running and qwen3:14b and qwen3:8b pulled):
    .venv/bin/python -m scripts.demo_latency 575 --traces_dir <folder with the pilot's trace_<id>.json> --warmup

Runs the real pipeline with graph.py's node functions, attempt cap 1, oracle mode: three
diagnoses (14B forward, 14B backward, 8B forward), a vote, the repair, the replay and the check
(format check + scorer; plus the format fix if the check asks for one). voting.vote() is still
a stub, so this script uses a plain local 2-of-3 vote, for timing only.

Models are swapped in the same order as on the T4 (14B, 8B, 14B, 8B). Before each swap the
other model is unloaded and the next one is loaded with the exact options its calls use (the 8B
runs with num_ctx 16384 as a diagnoser and 8192 as the worker, which Ollama treats as a reload),
so each load is timed as its own row. --warmup then sends one short throwaway prompt to the
loaded model before the phase is timed (it does not fill the prompt cache for the real prompt).
Each phase also shows Ollama's own prompt-evaluation and generation time.

With --compare_dir (default: the Colab v3 run of the 14B forward diagnoser), the diagnosis,
repair and answer are compared with that run's rows for the same task. Writes nothing.
"""
import argparse
import json
import os
import resource
import subprocess
import threading
import time

import requests

from agentreplay import data, graph as g
from agentreplay.agent import OllamaLLM
from agentreplay.baselines import FROZEN_TEACHER, FROZEN_WORKER, check_model
from scripts.run_baselines import load_failed_traces, read_rows
from scripts.run_graph import DIAGNOSERS

COLAB_V3 = os.path.join("results", "repair", "qwen3-8b_20261106-0703", "qwen3-14b_forward_v3")
WARMUP = [{"role": "user", "content": "Reply with the single word OK."}]


def local_vote(diagnoses):
    """Timing stand-in for voting.vote(): 2 of 3 agree on faulty_step; NONE/None abstain."""
    votes = [d.get("faulty_step") if d and d.get("faulty_step") not in (None, "NONE") else None for d in diagnoses]
    for v in votes:
        if v is not None and votes.count(v) >= 2:
            return {"decision": v, "votes": votes, "n_agree": votes.count(v)}
    return {"decision": None, "votes": votes, "n_agree": 0}


class TimedLLM(OllamaLLM):
    """OllamaLLM that also keeps Ollama's own timings of every call (seconds)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = []

    def chat(self, messages):
        r = requests.post(f"{self.host}/api/chat", json={"model": self.model, "messages": messages, "stream": False,
                                                          "think": False, "options": self.options}, timeout=900)
        r.raise_for_status()
        d = r.json()
        self.calls.append({k: d.get(k, 0) for k in ("prompt_eval_count", "eval_count")}
                          | {k: d.get(k, 0) / 1e9 for k in ("load_duration", "prompt_eval_duration", "eval_duration")})
        return d["message"]["content"], {"prompt_tokens": d.get("prompt_eval_count", 0),
                                         "completion_tokens": d.get("eval_count", 0)}


def teacher_llm(host):
    llm = TimedLLM(model=FROZEN_TEACHER["model"], host=host, num_ctx=g.TEACHER_CTX)
    assert llm.options == g.teacher_llm(FROZEN_TEACHER["model"], 1, host).options  # same as the loop's attempt 1
    return llm


# ---- Ollama model management -------------------------------------------------------------------

def unload_all(host):
    for m in requests.get(f"{host}/api/ps", timeout=30).json().get("models", []):
        requests.post(f"{host}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=120)
    for _ in range(60):  # wait until Ollama reports nothing loaded
        if not requests.get(f"{host}/api/ps", timeout=30).json().get("models"):
            return
        time.sleep(0.5)


def load(host, llm):
    """Load llm.model with llm's options, without a prompt."""
    r = requests.post(f"{host}/api/generate", json={"model": llm.model, "options": llm.options, "keep_alive": "30m"},
                      timeout=900)
    r.raise_for_status()


def loaded(host):
    return [(m["name"], m.get("size", 0), m.get("size_vram", 0), m.get("context_length"))
            for m in requests.get(f"{host}/api/ps", timeout=30).json().get("models", [])]


# ---- memory ------------------------------------------------------------------------------------

class PeakRSS(threading.Thread):
    """Polls the summed RSS of all Ollama processes (server + model runners) every 0.25 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = threading.Event()

    def sample(self):
        out = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True).stdout
        return sum(int(line.split(None, 1)[0]) * 1024 for line in out.splitlines()
                   if line.strip() and "ollama" in line.split(None, 1)[-1].lower())

    def run(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.sample())
            time.sleep(0.25)


def gb(n):
    return f"{n / 1e9:.1f} GB"


# ---- comparison with the Colab run -------------------------------------------------------------

def compare(compare_dir, task_id, state):
    diag = {r["task_id"]: r for r in read_rows(os.path.join(compare_dir, "diagnoses.jsonl"))}.get(task_id)
    rep = {r["task_id"]: r for r in read_rows(os.path.join(compare_dir, "repairs.jsonl"))}.get(task_id)
    out = {r["task_id"]: r for r in read_rows(os.path.join(compare_dir, "outcomes.jsonl"))}.get(task_id)
    if not (diag and rep and out) or not state["attempts"]:
        print(f"\nNo comparison: task {task_id} is not in {compare_dir}, or nothing was repaired here.")
        return
    a, mine = state["attempts"][0], state["diagnoses"][0]
    fix, theirs = a["fix"], rep["fix"]
    same = {
        "diagnosis (14B forward: step, category, reason)":
            (mine["faulty_step"], mine["category"], mine["reason"]) == (diag["faulty_step"], diag["category"], diag["reason"]),
        "route": a["route"] == rep["route"],
        "repair (kind and code/answer)": (fix["kind"], fix.get("repaired_code"), fix.get("repaired_answer"))
                                         == (theirs["kind"], theirs.get("repaired_code"), theirs.get("repaired_answer")),
        "final answer": a["final_answer"] == out["final_answer"],
        "recovered": bool(a.get("correct")) == bool(out["recovered"]),
    }
    print(f"\nSame as the Colab run ({compare_dir})?")
    for k, v in same.items():
        print(f"  {k:<50} {'same' if v else 'DIFFERENT'}")
    if not same["repair (kind and code/answer)"]:
        print("  here:  " + repr(fix.get("repaired_code") or fix.get("repaired_answer")))
        print("  Colab: " + repr(theirs.get("repaired_code") or theirs.get("repaired_answer")))


# ---- main --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_id", type=int)
    ap.add_argument("--traces_dir", required=True, help="folder with the dev pilot's trace_<id>.json files")
    ap.add_argument("--warmup", action="store_true", help="one throwaway prompt to each model after it loads, untimed")
    ap.add_argument("--compare_dir", default=COLAB_V3, help="run_repair output to compare with ('' to skip)")
    ap.add_argument("--host", default="http://localhost:11434")
    args = ap.parse_args()
    host = args.host

    check_model(FROZEN_TEACHER["model"], FROZEN_TEACHER["id"], host)
    check_model(FROZEN_WORKER["model"], FROZEN_WORKER["id"], host)
    version = requests.get(f"{host}/api/version", timeout=30).json().get("version")
    task = next((q for q in data.load(data.download()) if q["id"] == args.task_id), None)
    if task is None:
        raise SystemExit(f"No DABench task {args.task_id}.")
    if data.split_of(task["file_name"]) != "dev":
        raise SystemExit(f"Task {args.task_id} is not in the dev split.")
    trace = load_failed_traces(args.traces_dir, [task], FROZEN_WORKER["model"])[task["id"]]

    diag_llms = {m: TimedLLM(model=m, host=host, num_ctx=g.TEACHER_CTX) for m, _ in DIAGNOSERS}
    teacher = teacher_llm(host)
    worker = TimedLLM(model=FROZEN_WORKER["model"], host=host)  # temperature 0, num_ctx 8192, as in the pilot
    models = g.Models(diagnosers=[(diag_llms[m], p) for m, p in DIAGNOSERS], teacher=lambda n: teacher,
                      worker=worker, vote=local_vote)
    state = g.initial_state(task, trace, "oracle", attempt_cap=1)

    rows, peak_loaded = [], 0  # (label, wall seconds, ollama call timings or None)
    mem = PeakRSS()
    mem.start()

    def timed(label, fn, llm=None, setup=False):
        n0 = len(llm.calls) if llm else 0
        t0 = time.time()
        out = fn()
        rows.append((label, time.time() - t0, llm.calls[n0:] if llm else None, setup))
        return out

    def swap_to(llm, label):
        nonlocal peak_loaded
        timed("unload models", lambda: unload_all(host), setup=True)
        timed(f"load {label}", lambda: load(host, llm), setup=True)
        if args.warmup:
            probe = TimedLLM(model=llm.model, host=host, num_ctx=llm.options["num_ctx"])
            probe.options = dict(llm.options)
            timed(f"warmup {llm.model} (not part of the pipeline)", lambda: probe.chat(WARMUP), setup=True)
        peak_loaded = max(peak_loaded, sum(size for _, size, _, _ in loaded(host)))
        for name, size, vram, ctx in loaded(host):
            print(f"  loaded {name}: {gb(size)} total, {gb(vram)} on GPU, context {ctx}")

    def node(label, name, llm=None):
        state.update(timed(label, lambda: g.NODES[name](state, models), llm))

    t_start = time.time()
    print(f"Task {task['id']} ({task['level']}): {len(trace['steps'])} steps, answer {trace['final_answer']!r}; "
          f"Ollama {version}; warmup {'on' if args.warmup else 'off'}")

    swap_to(diag_llms["qwen3:14b"], "qwen3:14b, num_ctx 16384")
    for i, (m, p) in enumerate(DIAGNOSERS):
        if m == "qwen3:8b":
            swap_to(diag_llms["qwen3:8b"], "qwen3:8b, num_ctx 16384 (diagnoser)")
        state.update(timed(f"diagnose {i + 1}: {m} {p}", lambda i=i: g.diagnose_one(state, i, models), diag_llms[m]))
        d = state["diagnoses"][i]
        print(f"  -> faulty_step {d['faulty_step']} ({d['category']}), {d['llm_calls']} call(s)")
    node("vote (local 2-of-3)", "vote")
    print(f"  -> {state['vote']}; format route {state['route']['route']}")

    if state["status"] == "abstained":
        print("The vote abstained, so there is nothing to repair; rerun on another task to time a repair.")
    else:
        while state["status"] == "running":
            label = "format fix" if state["format_fix_pending"] else "repair"
            swap_to(teacher, "qwen3:14b, num_ctx 16384")
            node(f"{label}: qwen3:14b", "repair", teacher)
            cur = state["current"]
            fix = cur["format_fix"] if state["format_fix_pending"] else cur["fix"]
            print(f"  -> {fix['kind']} via {cur['route']}")
            if fix["kind"] == "code":
                swap_to(worker, "qwen3:8b, num_ctx 8192 (worker)")
            node(f"replay{' (answer only, no model)' if fix['kind'] != 'code' else ''}: qwen3:8b", "replay", worker)
            info = state["current"].get("format_replay" if state["format_fix_pending"] else "replay")
            if info:
                print(f"  -> {info['steps']} steps, {info['llm_calls']} worker calls, answer {info['final_answer']!r}")
            node("check (format check + scorer)", "check")
        a = state["attempts"][-1]
        print(f"  -> {state['status']}: correct {a.get('correct')}, bucket {a['bucket']}")
    total = time.time() - t_start

    mem.stop.set()
    mem.join()
    print("\nWall-clock time per phase (prompt eval / generation: Ollama's own timings; tokens in brackets)")
    for label, s, calls, _ in rows:
        extra = ""
        if calls:
            pe, ev = sum(c["prompt_eval_duration"] for c in calls), sum(c["eval_duration"] for c in calls)
            pt, et = sum(c["prompt_eval_count"] for c in calls), sum(c["eval_count"] for c in calls)
            extra = f"  prompt eval {pe:6.1f} s [{pt:>5}]  generation {ev:5.1f} s [{et:>4}]  {len(calls)} call(s)"
        print(f"  {label:<52} {s:7.1f} s{extra}")
    setup = sum(s for _, s, _, is_setup in rows if is_setup)
    print(f"  {'total':<52} {total:7.1f} s   (loads/unloads/warmups {setup:.1f} s, pipeline {total - setup:.1f} s)")
    print("\nPeak memory")
    print(f"  Ollama processes, summed RSS (polled every 0.25 s): {gb(mem.peak)}")
    print(f"  Largest model allocation Ollama reported (/api/ps):   {gb(peak_loaded)}")
    print(f"  This Python process (ru_maxrss):                     {gb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}")
    if args.compare_dir:
        compare(args.compare_dir, task["id"], state)


if __name__ == "__main__":
    main()
