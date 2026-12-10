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
        load_task=lambda tid: task, load_trace=load_trace, run_live=run_live)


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
    return " ".join(str(x.value) for kind in ("success", "info", "error", "caption") for x in getattr(at.sidebar, kind))


def test_warmup_is_remembered_across_task_and_mode_changes(task, tmp_path):
    be = fake_backend(task, tmp_path)
    calls = []
    be.warmup = lambda: calls.append(1) or {"ok": True, "seconds": {}, "message": "Warmed up qwen3:14b (1.0 s)."}
    at = app(be)
    assert "Not warmed up yet" in sidebar_texts(at)
    at = at.sidebar.button(key="warmup").click().run()
    assert re.search(r"Warmed up at \d\d:\d\d", sidebar_texts(at)) and "Not warmed up" not in sidebar_texts(at)
    at.sidebar.radio(key="task").set_value(759)
    at = at.run()
    at.sidebar.radio(key="mode").set_value("full")
    at = at.run()
    page = sidebar_texts(at)
    assert re.search(r"Warmed up at \d\d:\d\d", page) and "Not warmed up" not in page
    assert "Warmed up qwen3:14b (1.0 s)." in page and len(calls) == 1  # no warm-up on reruns
    assert at.sidebar.button(key="warmup").disabled is False  # still there to rerun by hand
    at = at.sidebar.button(key="warmup").click().run()
    assert len(calls) == 2


def test_a_new_ollama_host_asks_for_warmup_again(task, tmp_path):
    status = dict(UP)
    be = fake_backend(task, tmp_path)
    be.check_ollama = lambda: dict(status)
    at = app(be).sidebar.button(key="warmup").click().run()
    assert "Warmed up at" in sidebar_texts(at)
    status["host"] = "http://other:11434"
    at = at.sidebar.button(key="recheck").click().run()
    assert "Not warmed up yet" in sidebar_texts(at) and "Warmed up at" not in sidebar_texts(at)


def test_failed_warmup_shows_the_error_and_asks_again(task, tmp_path):
    be = fake_backend(task, tmp_path)
    be.warmup = lambda: {"ok": False, "seconds": {}, "message": "Warm-up of qwen3:14b failed: refused"}
    at = app(be).sidebar.button(key="warmup").click().run()
    assert "Warm-up of qwen3:14b failed" in sidebar_texts(at) and "Warmed up at" not in sidebar_texts(at)
    at = at.run()
    assert "Not warmed up yet" in sidebar_texts(at)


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
