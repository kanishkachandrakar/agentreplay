"""Demo backend: one task through the repair loop live, with progress events for the UI.

It reuses agentreplay/graph.py's node functions and routing (diagnose_one, vote_node, repair_node,
replay_node, check_node, next_node) and scripts/run_graph.py's models, so the demo runs exactly
the evaluated pipeline (oracle mode, attempt cap 1 by default). Nothing here decides anything.

    check_ollama()  is Ollama reachable, with qwen3:8b and qwen3:14b at the frozen IDs?
    warmup()        one throwaway prompt to each model (8B first, 14B last: the loop's first call is the 14B)
    keep_warm()     a one-token prompt to the 14B, so Ollama keeps it loaded (the page's Keep warm toggle)
    run_live(task_id, mode="full" | "fast", on_progress=callback)

on_progress gets one event per phase, as a dict {phase, status, seconds, payload}:

    phase     status   payload
    diagnose  done     diagnoser, model, prompt, faulty_step, category, reason, saved
    vote      done     decision, votes, n_agree, target, route, repairs, saved
    repair    done     attempt, format_fix, kind, step, repaired_code or repaired_answer, route
    replay    step     one replayed step as it runs: step, kind (rerun / repaired / new), code, output, error
    replay    done     format_fix, final_answer, stop_reason, steps, tokens, llm_calls, tool_calls
    check     done     format_fix_due, format_problems; at the end of an attempt also correct, bucket,
                       final_answer, failure_type, status
    end       done     status, recovered, outcome (graph.outcome(): tokens, calls, seconds per phase)
    <any>     error    message, error  (Ollama unreachable or dropped mid-run, missing trace, ...)

"fast" mode loads the saved diagnoses and vote from demo/saved/task_<id>.json (from the dev
oracle cap-1 run), sends them with saved=True, and runs repair -> replay -> check live.
An error is an event, never an exception: run_live returns {"ok": False, ...} after it.

Every model call from here sends keep_alive=KEEP_ALIVE ("60m"), so Ollama keeps the model loaded for
an hour after it whatever the server's OLLAMA_KEEP_ALIVE is. The server still holds one model at a
time (OLLAMA_MAX_LOADED_MODELS=1 on the Colab T4), so a call to the other model swaps it out.

Environment:
    OLLAMA_HOST         default http://localhost:11434 (a bare host:port gets http://)
    AGENTREPLAY_TRACES  folder with the worker's trace_<id>.json (default: demo/traces, the committed
                        dev pilot traces of the demo tasks)

Usage (from the repo root):  python -m demo.backend 575 --mode fast
"""
import argparse
import dataclasses
import json
import os
import time

import requests

from agentreplay import data, graph as g
from agentreplay.agent import OllamaLLM, ollama_headers
from agentreplay.baselines import FROZEN_TEACHER, FROZEN_WORKER, check_model
from scripts.run_baselines import load_failed_traces
from scripts.run_graph import make_models

DEFAULT_HOST = "http://localhost:11434"
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_DIR = os.path.join(DEMO_DIR, "saved")
TRACES_DIR = os.path.join(DEMO_DIR, "traces")  # the dev pilot traces of the demo tasks, committed
MODES = ("full", "fast")
REQUIRED = (FROZEN_WORKER, FROZEN_TEACHER)
CLIP = 2000  # characters of a step's output or error sent to the UI
KEEP_ALIVE = "60m"  # sent with every model call from the demo (evaluated runs send none)


def ollama_host():
    host = (os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    return host if "://" in host else "http://" + host


def traces_dir():
    return os.environ.get("AGENTREPLAY_TRACES") or TRACES_DIR


def _clip(text):
    return text if text is None or len(text) <= CLIP else text[:CLIP] + " ...[truncated]"


def _is_connection_error(e):
    return isinstance(e, (requests.ConnectionError, requests.Timeout))


# ---- Ollama ------------------------------------------------------------------------------------

def check_ollama(host=None):
    """{"ok", "host", "version", "models": {name: ID}, "message"}. Never raises."""
    host = host or ollama_host()
    out = {"ok": False, "host": host, "version": None, "models": {}, "message": ""}
    try:
        for m in REQUIRED:
            digest, out["version"] = check_model(m["model"], m["id"], host)
            out["models"][m["model"]] = digest[:12]
    except Exception as e:  # noqa: BLE001  (the point is to never crash)
        if _is_connection_error(e):
            out["message"] = (f"Ollama is not reachable at {host}. Start it with `ollama serve`, "
                              "or set OLLAMA_HOST to where it runs.")
        elif isinstance(e, RuntimeError):  # check_model: model missing or not the frozen ID
            out["message"] = str(e)
        else:
            out["message"] = f"Could not check Ollama at {host}: {e!r}"
        return out
    ids = ", ".join(f"{name} {mid}" for name, mid in out["models"].items())
    out.update(ok=True, message=f"Ollama {out['version']} at {host}: {ids} (frozen IDs).")
    return out


def teacher_llm(host):
    """The 14B as the loop's diagnosers and first repair call it (Ollama reloads a model when num_ctx changes)."""
    return OllamaLLM(model=FROZEN_TEACHER["model"], host=host, num_ctx=g.TEACHER_CTX, keep_alive=KEEP_ALIVE)


def worker_llm(host):
    return OllamaLLM(model=FROZEN_WORKER["model"], host=host, keep_alive=KEEP_ALIVE)  # the worker's default context


def live_models(host):
    """run_graph's models for the loop, with keep_alive=KEEP_ALIVE on every one (the teacher too, per attempt)."""
    models = make_models(host)
    for llm, _ in models.diagnosers:
        llm.keep_alive = KEEP_ALIVE
    models.worker.keep_alive = KEEP_ALIVE
    teacher = models.teacher

    def teacher_for(attempt):
        llm = teacher(attempt)
        llm.keep_alive = KEEP_ALIVE
        return llm

    return dataclasses.replace(models, teacher=teacher_for)


def warmup(host=None):
    """One throwaway prompt to each model, with the context size the loop uses for it: the 8B first
    and the 14B last, so the 14B is the model left loaded (with one model loaded at a time, the
    loop's first call, a 14B diagnosis or repair, then needs no load).
    Returns {"ok", "seconds": {model: s}, "message"}."""
    host = host or ollama_host()
    out = {"ok": True, "seconds": {}, "message": ""}
    for llm in (worker_llm(host), teacher_llm(host)):
        t0 = time.time()
        try:
            llm.chat([{"role": "user", "content": "Reply with OK."}])
        except Exception as e:  # noqa: BLE001
            out.update(ok=False, message=f"Warm-up of {llm.model} at {host} failed: {e!r}")
            return out
        out["seconds"][llm.model] = round(time.time() - t0, 1)
    out["message"] = "Warmed up " + ", ".join(f"{m} ({s} s)" for m, s in out["seconds"].items()) + "."
    return out


def keep_warm(host=None):
    """A one-token prompt to the 14B (same num_ctx as the loop, keep_alive=KEEP_ALIVE), so it stays
    loaded. Returns {"ok", "seconds", "message"}. Never raises."""
    host = host or ollama_host()
    llm = teacher_llm(host)
    body = {"model": llm.model, "messages": [{"role": "user", "content": "OK"}], "stream": False, "think": False,
            "keep_alive": KEEP_ALIVE, "options": {**llm.options, "num_predict": 1}}
    t0 = time.time()
    try:
        r = requests.post(f"{host}/api/chat", json=body, headers=ollama_headers(host), timeout=600)
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "seconds": round(time.time() - t0, 1),
                "message": f"Keep-warm ping to {llm.model} at {host} failed: {e!r}"}
    secs = round(time.time() - t0, 1)
    return {"ok": True, "seconds": secs, "message": f"{llm.model} answered in {secs} s"}


def now():
    """The clock the page's Keep warm uses (tests swap the backend for a fake one)."""
    return time.time()


# ---- inputs ------------------------------------------------------------------------------------

def load_task(task_id):
    for q in data.load(data.download()):
        if q["id"] == task_id:
            return q
    raise KeyError(f"No DABench question with id {task_id}.")


def load_trace(task):
    folder = traces_dir()
    try:
        return load_failed_traces(folder, [task], FROZEN_WORKER["model"])[task["id"]]
    except FileNotFoundError:
        raise FileNotFoundError(f"No trace_{task['id']}.json in {folder}. Copy it there from the dev pilot run "
                                "(results/pilot/qwen3-8b_20261106-0703), or set AGENTREPLAY_TRACES to the folder "
                                "that has it.") from None


def load_saved(task_id, saved_dir=SAVED_DIR):
    path = os.path.join(saved_dir, f"task_{task_id}.json")
    if not os.path.exists(path):
        have = sorted(int(f[5:-5]) for f in os.listdir(saved_dir) if f.startswith("task_")) if os.path.isdir(saved_dir) else []
        raise FileNotFoundError(f"No saved diagnoses for task {task_id} in {saved_dir}; fast mode has {have}.")
    with open(path) as f:
        return json.load(f)


# ---- payloads ----------------------------------------------------------------------------------

def diagnosis_payload(i, d, models, saved):
    llm, prompt = models.diagnosers[i]
    return {"diagnoser": i, "model": d.get("model", getattr(llm, "model", None)), "prompt": d.get("prompt", prompt),
            "faulty_step": d.get("faulty_step"), "category": d.get("category"), "reason": d.get("reason"),
            "saved": saved}


def step_payload(step):
    kind = "repaired" if step.get("repaired") else "rerun" if step.get("rerun") else "new"
    return {"step": step["step"], "kind": kind, "thought": _clip(step.get("thought")), "code": step.get("code"),
            "output": _clip(step.get("output")), "error": _clip(step.get("error"))}


def repair_payload(state):
    cur, fmt = state["current"], state["format_fix_pending"]
    fix = cur["format_fix"] if fmt else cur["fix"]
    out = {"attempt": cur["attempt"], "format_fix": fmt, "route": cur["route"], "kind": fix["kind"],
           "step": fix.get("step")}
    if fix["kind"] == "code":
        out["repaired_code"] = fix.get("repaired_code")
    elif fix["kind"] == "final_answer":
        out["repaired_answer"] = fix.get("repaired_answer")
    return out, fix.get("seconds")


def replay_payload(state, fmt):
    info = state["current"]["format_replay" if fmt else "replay"]
    if info is None:  # the repair abstained, so nothing was replayed
        return {"format_fix": fmt, "replayed": False}, None
    return {"format_fix": fmt, "replayed": True,
            **{k: info[k] for k in ("final_answer", "stop_reason", "steps", "tokens", "llm_calls", "tool_calls")}}, \
        info.get("seconds")


def check_payload(state):
    if state["format_fix_pending"]:  # the code repair's answer fails the format check: one format fix is due
        return {"format_fix_due": True, "format_problems": state["current"]["format_problems_after"]}
    a = state["attempts"][-1]
    return {"format_fix_due": False, "attempt": a["attempt"], "correct": a.get("correct"), "bucket": a["bucket"],
            "final_answer": a["final_answer"], "failure_type": a.get("failure_type"),
            "format_problems": a["format_problems"], "status": state["status"]}


# ---- the run -----------------------------------------------------------------------------------

def run_live(task_id, mode="full", on_progress=None, *, host=None, models=None, task=None, trace=None,
             saved_dir=SAVED_DIR, attempt_cap=1):
    """Run task `task_id` through the loop and send progress events. Returns
    {"ok", "status", "events", "state"} ("status" is the loop's, or "error").

    models, task and trace are for tests; by default the models are run_graph's (Ollama at
    OLLAMA_HOST, checked first), the task comes from DABench and the trace from AGENTREPLAY_TRACES.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    host = host or ollama_host()
    events, t_start = [], time.time()
    state = None

    def send(phase, status, seconds=None, /, **payload):
        e = {"phase": phase, "status": status, "seconds": seconds, "payload": payload}
        events.append(e)
        if on_progress:
            on_progress(e)

    def fail(phase, e, seconds=None):
        if _is_connection_error(e):
            msg = f"Lost the connection to Ollama at {host} during {phase}. Check that it is running, then rerun."
        else:
            msg = f"{phase} failed: {e}"
        send(phase, "error", seconds, message=msg, error=repr(e))
        return {"ok": False, "status": "error", "events": events, "state": state}

    # Setup: Ollama, the task, its trace and (fast mode) the saved diagnoses.
    if models is None:
        chk = check_ollama(host)
        if not chk["ok"]:
            send("setup", "error", message=chk["message"], error=None)
            return {"ok": False, "status": "error", "events": events, "state": None}
        models = live_models(host)
    replay_t0 = [time.time()]
    models = dataclasses.replace(
        models, on_step=lambda s: send("replay", "step", round(time.time() - replay_t0[0], 1), **step_payload(s)))
    try:
        task = task or load_task(task_id)
        trace = trace or load_trace(task)
        saved = load_saved(task_id, saved_dir) if mode == "fast" else None
        state = g.initial_state(task, trace, "oracle", attempt_cap, len(models.diagnosers))
    except Exception as e:  # noqa: BLE001
        return fail("setup", e)

    # Diagnose: live (full) or saved (fast).
    if saved is not None:
        state["diagnoses"] = saved["diagnoses"]
        for i, d in enumerate(state["diagnoses"]):
            send("diagnose", "done", d.get("seconds"), **diagnosis_payload(i, d, models, saved=True))
        models = dataclasses.replace(models, vote=lambda diags: saved["vote"])
    else:
        for i in range(len(models.diagnosers)):
            t0 = time.time()
            try:
                state.update(g.diagnose_one(state, i, models))
            except Exception as e:  # noqa: BLE001
                return fail("diagnose", e, g._since(t0))
            d = state["diagnoses"][i]
            send("diagnose", "done", d["seconds"], **diagnosis_payload(i, d, models, saved=False))

    # Vote (no model calls), then repair -> replay -> check until the graph's routing says END.
    node = g.next_node("diagnose", state)
    while node != g.END:
        fmt = state["format_fix_pending"]
        t0 = replay_t0[0] = time.time()
        try:
            state.update(g.NODES[node](state, models))
        except Exception as e:  # noqa: BLE001
            return fail(node, e, g._since(t0))
        if node == "vote":
            v = state["vote"]
            send("vote", "done", g._since(t0), decision=v["decision"], votes=v["votes"], n_agree=v.get("n_agree"),
                 target=state["target"], route=state["route"]["route"], repairs=state["status"] != "abstained",
                 saved=saved is not None)
        elif node == "repair":
            payload, secs = repair_payload(state)
            send("repair", "done", secs, **payload)
        elif node == "replay":
            payload, secs = replay_payload(state, fmt)
            send("replay", "done", secs, **payload)
        else:
            send("check", "done", g._since(t0), **check_payload(state))
        node = g.next_node(node, state)

    out = g.outcome(state)
    send("end", "done", g._since(t_start), status=state["status"], recovered=out.get("recovered"), outcome=out)
    return {"ok": True, "status": state["status"], "events": events, "state": state}


def main():
    ap = argparse.ArgumentParser(description="Run one task through the repair loop and print its events.")
    ap.add_argument("task_id", type=int)
    ap.add_argument("--mode", default="full", choices=MODES)
    ap.add_argument("--warmup", action="store_true")
    args = ap.parse_args()
    chk = check_ollama()
    print(chk["message"])
    if not chk["ok"]:
        raise SystemExit(1)
    if args.warmup:
        print(warmup()["message"])

    def show(e):
        p = {k: v for k, v in e["payload"].items() if k not in ("outcome", "code", "repaired_code", "thought")}
        print(f"[{e['phase']:>8} {e['status']:<5} {e['seconds'] if e['seconds'] is not None else '-':>6}] "
              f"{json.dumps(p, default=str)[:300]}")

    result = run_live(args.task_id, args.mode, show)
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
