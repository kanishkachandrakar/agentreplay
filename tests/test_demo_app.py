"""Smoke tests for the Streamlit demo (demo/app.py) with streamlit's AppTest and a fake backend.

The fake backend runs the real demo.backend.run_live with the fake models of test_demo_backend,
so the page is driven by real events. No GPU, Ollama or dataset needed.
Run from the repo root:  python -m pytest tests -q
"""
import os
import re
import types

import pytest
import requests
import streamlit as st
from streamlit.testing.v1 import AppTest

from demo import backend
from tests.test_demo_backend import save_state
from tests.test_diagnose import GOLD, ScriptedLLM, failed_trace, task  # noqa: F401  (fixture)
from tests.test_graph import FIX_RIGHT, models

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo", "app.py")
UP = {"ok": True, "host": "http://fake:11434", "version": "0.40.16", "models": {},
      "message": "Ollama 0.40.16 at http://fake:11434: qwen3:8b 500a1f067a9f, qwen3:14b bdbd181c33f2 (frozen IDs)."}
DOWN = {"ok": False, "host": "http://fake:11434", "version": None, "models": {},
        "message": "Ollama is not reachable at http://fake:11434. Start it with `ollama serve`, "
                   "or set OLLAMA_HOST to where it runs."}


def fake_backend(task, tmp_path, status=UP, trace_error=None):
    trace = failed_trace(task)
    for tid in (759, 575, 643):  # one saved state per sample task, for fast mode
        save_state(tmp_path / f"task_{tid}.json", task)

    def load_trace(t):
        if trace_error:
            raise trace_error
        return trace

    def run_live(task_id, mode, on_progress):
        return backend.run_live(task_id, mode, on_progress, models=models({1: ScriptedLLM([FIX_RIGHT])}),
                                task=task, trace=trace, saved_dir=str(tmp_path))

    return types.SimpleNamespace(
        check_ollama=lambda: dict(status), ollama_host=lambda: status["host"],
        warmup=lambda: {"ok": True, "seconds": {}, "message": "Warmed up."},
        keep_warm=lambda: {"ok": True, "seconds": 0.2, "message": "qwen3:14b answered in 0.2 s"},
        now=lambda: 1_000_000.0,
        load_task=lambda tid: task, load_trace=load_trace, run_live=run_live)


@pytest.fixture(autouse=True)
def fresh_ollama_log():
    """The page keeps warm-ups in st.cache_resource, which outlives an AppTest: start each test empty."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def app(be):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["backend"] = be
    return at.run()


def texts(at):
    return " ".join(str(x.value) for kind in ("markdown", "caption", "success", "error", "warning")
                    for x in getattr(at, kind))


def test_page_loads(task, tmp_path):
    at = app(fake_backend(task, tmp_path))
    assert not at.exception
    assert UP["message"] in at.sidebar.success[0].value
    assert "Mean temperature in Fahrenheit?" in texts(at)
    assert list(at.sidebar.radio(key="task").options) == ["Task 575", "Task 643", "Task 759"]
    assert at.sidebar.radio(key="task").value == 575  # the default
    assert at.button(key="run").disabled is False
    assert len(at.expander) == 2  # the failed run's two steps, collapsed until the vote names one


def test_fast_run_completes(task, tmp_path):
    at = app(fake_backend(task, tmp_path))
    at.sidebar.radio(key="mode").set_value("fast")
    at = at.button(key="run").click().run()
    assert not at.exception and not at.error
    page = texts(at)
    assert "Recovered by a code repair" in page
    assert f"@mean_f[{GOLD}]" in page and "shown only after scoring" in page
    assert "The vote names step 1" in page
    assert any("🔴 Step 1" in e.label for e in at.expander)
    assert "Cost:" in page and "tokens" in page and "tool calls" in page
    assert "s live (repair" in page and "n/a" not in page  # fast mode: the live repair and replay seconds
    answers = [c for c in at.code if c.language == "text"]
    assert any(c.value == f"@mean_f[{GOLD}]" for c in answers)  # answers are shown in full, wrapped
    assert all(c.proto.wrap_lines for c in answers)
    labels = [s.label for s in at.status]
    assert labels[0].startswith("Diagnosis 1/3") and labels[0].endswith("(saved)") and labels[-1].startswith("Done")
    assert all(s.state == "complete" for s in at.status)
    assert "saved from the frozen run" in page  # the fast-mode badge (st.badge renders as markdown)


def test_ollama_down_message(task, tmp_path):
    at = app(fake_backend(task, tmp_path, status=DOWN))
    assert not at.exception
    assert DOWN["message"] in at.sidebar.error[0].value
    assert any("Ollama is not available" in e.value for e in at.error)
    assert at.button(key="run").disabled is True


def test_missing_trace_is_a_message_not_a_stack_trace(task, tmp_path):
    err = FileNotFoundError("No trace_575.json in demo/traces.")
    at = app(fake_backend(task, tmp_path, trace_error=err))
    assert not at.exception
    assert any("Can't load task 575" in e.value and "No trace_575.json" in e.value for e in at.error)


def sidebar_texts(at):
    return " ".join(str(x.value) for kind in ("success", "info", "warning", "error", "caption")
                    for x in getattr(at.sidebar, kind))


def counting(be, name, result):
    calls = []
    setattr(be, name, lambda: calls.append(1) or dict(result))
    return calls


def test_warmup_survives_reruns_and_a_new_session(task, tmp_path):
    be = fake_backend(task, tmp_path)
    calls = counting(be, "warmup", {"ok": True, "seconds": {}, "message": "Warmed up qwen3:8b (1.0 s), qwen3:14b (2.0 s)."})
    at = app(be)
    assert "Last warm-up: none on this host." in sidebar_texts(at)
    assert at.button(key="run").disabled is False  # Run never waits for a warm-up
    assert not at.sidebar.info and "Not warmed up" not in sidebar_texts(at)  # no nag
    at = at.sidebar.button(key="warmup").click().run()
    assert re.search(r"Last warm-up \d\d:\d\d: Warmed up qwen3:8b", sidebar_texts(at))
    at.sidebar.radio(key="task").set_value(759)
    at = at.run()
    at.sidebar.radio(key="mode").set_value("full")
    at = at.run()
    assert re.search(r"Last warm-up \d\d:\d\d", sidebar_texts(at))
    at2 = app(be)  # a new page session, as after a reconnect past the session TTL or a reload
    assert re.search(r"Last warm-up \d\d:\d\d", sidebar_texts(at2)) and len(calls) == 1
    at2 = at2.sidebar.button(key="warmup").click().run()  # still there to rerun by hand
    assert len(calls) == 2


def test_a_new_ollama_host_has_no_warmup_yet(task, tmp_path):
    status = dict(UP)
    be = fake_backend(task, tmp_path)
    be.check_ollama = lambda: dict(status)
    at = app(be).sidebar.button(key="warmup").click().run()
    assert "Last warm-up " in sidebar_texts(at) and "none" not in sidebar_texts(at)
    status["host"] = "http://other:11434"
    at = at.sidebar.button(key="recheck").click().run()
    assert "Last warm-up: none on this host." in sidebar_texts(at)
    assert at.button(key="run").disabled is False


def test_failed_warmup_is_a_warning_and_keeps_the_last_one(task, tmp_path):
    be = fake_backend(task, tmp_path)
    at = app(be).sidebar.button(key="warmup").click().run()
    be.warmup = lambda: {"ok": False, "seconds": {}, "message": "Warm-up of qwen3:14b failed: refused"}
    at = at.sidebar.button(key="warmup").click().run()
    assert "Warm-up of qwen3:14b failed" in sidebar_texts(at) and "Last warm-up " in sidebar_texts(at)
    assert not at.sidebar.error and at.button(key="run").disabled is False
    at = at.run()
    assert "failed" not in sidebar_texts(at)  # shown once, not kept


def test_keep_warm_pings_the_14b_every_4_minutes(task, tmp_path):
    clock = [1_000_000.0]
    be = fake_backend(task, tmp_path)
    be.now = lambda: clock[0]
    pings = counting(be, "keep_warm", {"ok": True, "seconds": 0.2, "message": "qwen3:14b answered in 0.2 s"})
    at = app(be)
    assert at.sidebar.toggle(key="keep_warm").value is True  # on by default
    assert pings == []  # opening the page doesn't ping
    clock[0] += 120
    at = at.run()
    assert pings == []
    clock[0] += 120  # 4 minutes since the page opened
    at = at.run()
    assert len(pings) == 1 and "Last keep-warm ping" in sidebar_texts(at)
    at.sidebar.radio(key="task").set_value(759)
    at = at.run()
    assert len(pings) == 1  # a rerun right after doesn't ping again
    clock[0] += 240
    at = at.run()
    assert len(pings) == 2
    at = at.sidebar.button(key="warmup").click().run()  # a warm-up restarts the clock
    clock[0] += 200
    at = at.run()
    assert len(pings) == 2
    at.sidebar.toggle(key="keep_warm").set_value(False)
    clock[0] += 1000
    at = at.run()
    assert len(pings) == 2 and "keep-warm" not in sidebar_texts(at)


def test_keep_warm_failure_is_shown_and_retried_at_the_next_tick(task, tmp_path):
    clock = [1_000_000.0]
    be = fake_backend(task, tmp_path)
    be.now = lambda: clock[0]
    pings = counting(be, "keep_warm", {"ok": False, "seconds": 0.0, "message": "Keep-warm ping failed: refused"})
    at = app(be)
    clock[0] += 240
    at = at.run()
    assert len(pings) == 1 and "Keep-warm ping at" in sidebar_texts(at) and "failed" in sidebar_texts(at)
    at = at.run()
    assert len(pings) == 1  # not on every rerun
    clock[0] += 240
    at = at.run()
    assert len(pings) == 2


def test_keep_warm_does_not_ping_when_ollama_is_down(task, tmp_path):
    clock = [1_000_000.0]
    be = fake_backend(task, tmp_path, status=DOWN)
    be.now = lambda: clock[0]
    pings = counting(be, "keep_warm", {"ok": True, "seconds": 0.2, "message": "x"})
    at = app(be)
    clock[0] += 1000
    at = at.run()
    assert pings == [] and not at.exception


def test_ollama_dropping_mid_run_shows_the_message(task, tmp_path):
    class Drops:
        model = "qwen3:8b"

        def chat(self, messages):
            raise requests.ConnectionError("refused")

    be = fake_backend(task, tmp_path)
    be.run_live = lambda tid, mode, cb: backend.run_live(
        tid, mode, cb, models=models({1: ScriptedLLM([FIX_RIGHT])}, worker=Drops()), task=task,
        trace=failed_trace(task), saved_dir=str(tmp_path))
    at = app(be)
    at = at.button(key="run").click().run()
    assert not at.exception
    assert any("Lost the connection to Ollama" in e.value for e in at.error)
