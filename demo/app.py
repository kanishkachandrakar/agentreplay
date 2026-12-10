"""AgentReplay live demo: one page on top of demo/backend.py.

Run from the repo root (with the .venv active):  streamlit run demo/app.py

The sidebar shows Ollama's status, the task picker (demo/sample_inputs.json), the mode, a
warm-up button with the time of the last warm-up (information only: Run never waits for it) and a
Keep warm toggle that pings the 14B every 4 minutes while the page is open. The main page shows the question and the failed run, then follows run_live's
events: the progress list, the three diagnoses and the vote, the repair next to the original,
the replayed steps as they run, the verdict (gold shown only after scoring) and the cost.
Every page element is drawn from the event list, so the page looks the same live and after a rerun.

Tests swap the backend by putting an object with the same functions in st.session_state["backend"].
"""
import json
import os
import sys
import threading
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:  # `streamlit run demo/app.py` puts demo/ on the path, not the repo root
    sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the backend's data and default paths are relative to the repo root

import streamlit as st  # noqa: E402

SAMPLES = os.path.join(ROOT, "demo", "sample_inputs.json")
SAVED_BADGE = "saved from the frozen run"
KEEP_WARM_EVERY = 240  # seconds between Keep warm pings to the 14B


def get_backend():
    if "backend" not in st.session_state:
        from demo import backend
        st.session_state["backend"] = backend
    return st.session_state["backend"]


def samples():
    with open(SAMPLES) as f:
        return json.load(f)["tasks"]


# ---- reading the event list --------------------------------------------------------------------

def of(events, phase, status="done"):
    return [e for e in events if e["phase"] == phase and e["status"] == status]


def error_event(events):
    return next((e for e in events if e["status"] == "error"), None)


def next_phase(events):
    """The phase run_live is working on now, from the events so far (None once it has ended)."""
    if not events:
        return "Diagnosis 1/3"
    if error_event(events) or of(events, "end"):
        return None
    last = [e for e in events if e["status"] != "step"][-1] if any(e["status"] != "step" for e in events) else None
    if last is None or last["phase"] == "diagnose":
        n = len(of(events, "diagnose"))
        return f"Diagnosis {n + 1}/3" if n < 3 else "Vote"
    if last["phase"] == "vote":
        return "Repair" if last["payload"]["repairs"] else "Finishing"
    if last["phase"] == "repair":
        steps = [e for e in events[events.index(last):] if e["status"] == "step"]
        return f"Replay: step {steps[-1]['payload']['step']} done" if steps else "Replay"
    if last["phase"] == "replay":
        return "Check"
    if last["phase"] == "check":
        return "Format fix: repair" if last["payload"]["format_fix_due"] else "Finishing"
    return None


def progress_rows(events):
    """[(label, state, seconds)] for the progress list; state is complete, running or error."""
    rows = []
    n_diag = 0
    for e in events:
        p, s, secs = e["payload"], e["status"], e["seconds"]
        if s == "step":
            continue
        if s == "error":
            rows.append((f"{e['phase'].capitalize()} failed", "error", secs))
            continue
        fmt = "Format fix: " if p.get("format_fix") else ""
        if e["phase"] == "diagnose":
            n_diag += 1
            label = f"Diagnosis {n_diag}/3 ({p['model']}, {p['prompt']})"
        elif e["phase"] == "vote":
            label = "Vote"
        elif e["phase"] == "repair":
            label = f"{fmt}repair".capitalize() if fmt else "Repair"
        elif e["phase"] == "replay":
            label = f"{fmt}replay ({p.get('steps', 0)} steps)" if p.get("replayed") else f"{fmt}replay (nothing to replay)"
            label = label[0].upper() + label[1:]
        elif e["phase"] == "check":
            label = "Check: format fix due" if p["format_fix_due"] else "Check"
        elif e["phase"] == "end":
            label = "Done"
        else:
            label = e["phase"]
        rows.append((label, "complete", "saved" if p.get("saved") else secs))
    return rows


def final_check(events):
    return next((e["payload"] for e in reversed(of(events, "check")) if not e["payload"]["format_fix_due"]), None)


# ---- drawing -----------------------------------------------------------------------------------

def show_answer(answer):
    """A final answer in full: wrapped, not cut off (answers can be long or span several lines)."""
    st.code(answer if answer is not None else "(none)", language="text", wrap_lines=True)


def cost_line(outcome, saved):
    """Tokens, LLM calls, tool calls and seconds. With saved diagnoses (fast mode) the diagnoses have
    no live time, so the seconds are the live repair and replay (and the tokens and calls include the
    saved diagnoses' cost from the frozen run)."""
    secs = outcome["seconds"]
    parts = [f"{outcome['tokens']['total']:,} tokens", f"{outcome['llm_calls']['total']} LLM calls",
             f"{outcome['tool_calls']} tool calls"]
    if secs["total"] is not None and not saved:
        parts.append(f"{secs['total']:.1f} s")
    else:
        live = round((secs.get("repair") or 0) + (secs.get("replay") or 0), 1)
        parts.append(f"{live:.1f} s live (repair {secs.get('repair') or 0:.1f} s, replay {secs.get('replay') or 0:.1f} s)")
    text = "Cost: " + " · ".join(parts)
    return text + (" · diagnoses saved: their tokens and calls are from the frozen run" if saved else "")


def badge_saved():
    st.badge(SAVED_BADGE, icon=":material/inventory_2:", color="violet")


def faulty_label(decision):
    if decision is None:
        return "the vote abstained"
    return "the final answer (FINAL)" if decision == "FINAL" else f"step {decision}"


def draw_failed_run(task, trace, decision):
    st.subheader("The failed run")
    if decision is not None:
        st.markdown(f":red[**The vote names {faulty_label(decision)} as the first faulty step.**]")
    for s in trace["steps"]:
        faulty = decision == s["step"]
        label = f"🔴 Step {s['step']}: faulty (the vote's pick)" if faulty else f"Step {s['step']}"
        with st.expander(label, expanded=False):
            if s.get("thought"):
                st.caption(s["thought"][:500])
            if s.get("code"):
                st.code(s["code"], language="python")
            st.text((s.get("output") or "(no output)")[:2000])
            if s.get("error"):
                st.error(s["error"][:1000])
    answer = trace.get("final_answer")
    if decision == "FINAL":
        st.markdown(":red[🔴 **Final answer** (faulty, the vote's pick):]")
    else:
        st.markdown("**Final answer:**")
    show_answer(answer if answer else f"none ({trace.get('stop_reason')})")


def draw_progress(events, running):
    st.subheader("Progress")
    for label, state, secs in progress_rows(events):
        tail = "" if secs is None else " (saved)" if secs == "saved" else f" ({secs:.1f} s)"
        st.status(label + tail, state=state)
    nxt = next_phase(events) if running else None
    if nxt:
        st.status(f"{nxt}…", state="running")


def draw_diagnoses(events, mode):
    diags, votes = of(events, "diagnose"), of(events, "vote")
    if not diags:
        return
    st.subheader("Diagnoses and vote")
    if mode == "fast":
        badge_saved()
    cols = st.columns(3)
    for col, e in zip(cols, diags):
        p = e["payload"]
        with col.container(border=True):
            st.markdown(f"**{p['model']}**, {p['prompt']}")
            st.markdown(f"Faulty step: **{p['faulty_step']}**")
            st.caption(f"Category: {p['category']}")
            st.write(p["reason"] or "")
    if votes:
        v = votes[0]["payload"]
        with st.container(border=True):
            st.markdown(f"**Vote** {v['votes']}: {v.get('n_agree') or 0} of 3 agree → **{faulty_label(v['decision'])}**")
            if not v["repairs"]:
                st.write("No majority, so the loop does not repair this run.")
            elif v["decision"] is None:
                st.write("No majority, but the answer is a format-only failure, so it goes to the format fix.")


def draw_repairs(events, trace):
    for e in of(events, "repair"):
        p = e["payload"]
        st.subheader("Format fix" if p["format_fix"] else f"Repair (attempt {p['attempt']})")
        if p["kind"] == "abstain":
            st.warning("The teacher's repair was a no-op, so the repair abstained.")
            continue
        left, right = st.columns(2)
        if p["kind"] == "code":
            orig = trace["steps"][p["step"]]["code"] if isinstance(p["step"], int) else None
            left.markdown(f"**Original step {p['step']}**")
            left.code(orig or "(no code)", language="python")
            right.markdown(f"**Repaired step {p['step']}**")
            right.code(p.get("repaired_code") or "", language="python")
        else:
            if p["format_fix"]:
                before = next((r["payload"].get("final_answer") for r in reversed(of(events, "replay"))
                               if not r["payload"]["format_fix"]), None)
            else:
                before = trace.get("final_answer")
            left.markdown("**Answer before**")
            with left:
                show_answer(before)
            right.markdown("**Repaired answer**")
            with right:
                show_answer(p.get("repaired_answer"))


def draw_replay(events):
    steps = of(events, "replay", "step")
    if not steps:
        return
    st.subheader("Replay")
    for e in steps:
        p = e["payload"]
        tag = {"rerun": "re-run as recorded", "repaired": "the repaired step", "new": "new step by the worker"}[p["kind"]]
        with st.expander(f"Step {p['step']}: {tag}", expanded=False):
            if p.get("code"):
                st.code(p["code"], language="python")
            st.text(p.get("output") or "(no output)")
            if p.get("error"):
                st.error(p["error"])
    for e in of(events, "replay"):
        if e["payload"].get("replayed"):
            name = "Format fix answer" if e["payload"]["format_fix"] else "Replayed answer"
            st.markdown(f"**{name}:**")
            show_answer(e["payload"].get("final_answer"))


def draw_verdict(events, task):
    chk, end = final_check(events), of(events, "end")
    if chk:
        st.subheader("Verdict")
        bucket = {"code": "code repair", "final_answer": "format fix", "abstain": "abstained"}.get(chk["bucket"], chk["bucket"])
        if chk.get("correct"):
            st.success(f"Recovered by a {bucket}. Final answer:")
        else:
            st.error(f"Not recovered ({bucket}; {chk.get('failure_type')}). Final answer:")
        show_answer(chk["final_answer"])
        gold = task.get("gold") or {}
        st.markdown("**Gold answer** (shown only after scoring): "
                    + ", ".join(f"`@{k}[{v}]`" for k, v in gold.items()))
    elif end and end[0]["payload"]["status"] == "abstained":
        st.subheader("Verdict")
        st.warning("The vote abstained, so nothing was repaired: not recovered.")
    if end:
        saved = any(e["payload"].get("saved") for e in of(events, "diagnose"))
        st.caption(cost_line(end[0]["payload"]["outcome"], saved))


def draw_main(task, trace, events, mode, running):
    st.markdown(f"**Question (task {task['id']}, {task.get('level')}):** {task['question']}")
    st.caption(f"Constraints: {task.get('constraints')}")
    st.caption(f"Required format: {task.get('format')}")
    votes = of(events, "vote")
    draw_failed_run(task, trace, votes[0]["payload"]["decision"] if votes else None)
    if events or running:
        draw_progress(events, running)
    err = error_event(events)
    if err:
        st.error(err["payload"]["message"])
    draw_diagnoses(events, mode)
    draw_repairs(events, trace)
    draw_replay(events)
    draw_verdict(events, task)


# ---- page --------------------------------------------------------------------------------------

@st.cache_resource
def ollama_log():
    """Warm-ups and keep-warm pings per Ollama host, shared by every page session of this Streamlit
    server. Not st.session_state: Streamlit drops a session whose websocket has been gone for
    server.disconnectedSessionTTL (120 s), e.g. a background tab or screen sharing, and the
    reconnect starts a new, empty session; a reload does the same."""
    return {"lock": threading.Lock(), "hosts": {}}


def host_log(host):
    """{"warmup": {at, message}, "ping": {at, ok, message}, "since": time the keep-warm clock started}."""
    return ollama_log()["hosts"].setdefault(host, {})


def hhmm(ts):
    return datetime.fromtimestamp(ts).strftime("%H:%M")


def draw_warmup(be, chk):
    """The Warm up button and the time of the last warm-up on this host, as information only."""
    log = host_log(chk.get("host") or be.ollama_host())
    if st.button("Warm up", key="warmup", disabled=not chk["ok"],
                 help="One prompt to each model (8B, then 14B) so the first run doesn't pay the load."):
        with st.spinner("Sending one prompt to each model…"):
            w = be.warmup()
        if w["ok"]:
            log["warmup"] = {"at": be.now(), "message": w["message"]}
            log["since"] = be.now()  # the 14B was just used: the keep-warm clock restarts
        else:
            st.warning(w["message"])
    if "warmup" in log:
        st.caption(f"Last warm-up {hhmm(log['warmup']['at'])}: {log['warmup']['message']}")
    else:
        st.caption("Last warm-up: none on this host.")


@st.fragment(run_every=KEEP_WARM_EVERY)
def draw_keep_warm(be, chk):
    """The Keep warm toggle. While the page is open (this fragment reruns every KEEP_WARM_EVERY
    seconds), ping the 14B once KEEP_WARM_EVERY seconds have passed since the last warm-up or ping on
    this host, or since the page was first opened. One server-wide lock, so several open pages don't
    ping together. Reruns (a new task or mode) don't ping."""
    on = st.toggle("Keep warm", value=True, key="keep_warm",
                   help=f"Ping the 14B with a one-token prompt every {KEEP_WARM_EVERY // 60} minutes while this "
                        "page is open, so it stays loaded (it is the first model each run calls).")
    if not chk["ok"]:
        return
    lock, log = ollama_log()["lock"], host_log(chk.get("host") or be.ollama_host())
    now = be.now()
    if on and lock.acquire(blocking=False):
        try:
            log.setdefault("since", now)
            if now - log["since"] >= KEEP_WARM_EVERY - 10:  # slack for the timer's jitter
                p = be.keep_warm()
                log["ping"] = {"at": now, "ok": p["ok"], "message": p["message"]}
                log["since"] = now  # a failed ping too: try again at the next tick, not on every rerun
        finally:
            lock.release()
    if on and "ping" in log:
        ping = log["ping"]
        st.caption(f"Last keep-warm ping {hhmm(ping['at'])}: {ping['message']}" if ping["ok"]
                   else f"Keep-warm ping at {hhmm(ping['at'])} failed: {ping['message']}")


def main():
    st.set_page_config(page_title="AgentReplay demo", layout="wide")
    be = get_backend()
    st.title("AgentReplay: find the faulty step, repair it, replay")

    with st.sidebar:
        st.header("Ollama")
        if "ollama" not in st.session_state or st.button("Recheck", key="recheck"):
            st.session_state["ollama"] = be.check_ollama()
        chk = st.session_state["ollama"]
        (st.success if chk["ok"] else st.error)(chk["message"])
        st.caption(f"Host: `{chk.get('host') or be.ollama_host()}`")

        st.header("Task")
        tasks = samples()
        by_id = {t["task_id"]: t for t in tasks}
        tid = st.radio("Task", list(by_id), key="task", label_visibility="collapsed",
                       format_func=lambda i: f"Task {i}", captions=[t["description"] for t in tasks])
        mode = st.radio("Mode", ("fast", "full"), key="mode", horizontal=True,
                        help="fast: the diagnoses and vote are saved from the frozen run; repair, replay and "
                             "check run live. full: everything runs live.")
        draw_warmup(be, chk)
        draw_keep_warm(be, chk)

    if st.session_state.get("shown") != (tid, mode):  # a new task or mode clears the last run
        st.session_state.update(events=[], shown=(tid, mode))

    try:
        task = be.load_task(tid)
        trace = be.load_trace(task)
    except Exception as e:  # noqa: BLE001  (a clear message, never a stack trace)
        st.error(f"Can't load task {tid}: {e}")
        return

    if not chk["ok"]:
        st.error(f"Ollama is not available, so the demo can't run. {chk['message']}")
    run = st.button("Run", key="run", type="primary", disabled=not chk["ok"])
    area = st.empty()
    if run:
        events = st.session_state["events"] = []

        def on_progress(e):
            events.append(e)
            with area.container():
                draw_main(task, trace, events, mode, running=True)

        with area.container():
            draw_main(task, trace, events, mode, running=True)
        try:
            be.run_live(tid, mode, on_progress)
        except Exception as e:  # noqa: BLE001
            events.append({"phase": "run", "status": "error", "seconds": None,
                           "payload": {"message": f"The run stopped: {e}"}})
    with area.container():
        draw_main(task, trace, st.session_state["events"], mode, running=False)


main()
