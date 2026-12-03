"""Tests for the step executor's time limit, on the main thread and on a worker thread
(the Streamlit demo runs its script on a worker thread, where signals don't work).

Run from the repo root:  python -m pytest tests -q
"""
import threading
import time

from agentreplay.executor import Executor


def in_thread(fn):
    out = {}
    t = threading.Thread(target=lambda: out.update(result=fn()))
    t.start()
    t.join(30)
    assert not t.is_alive()
    return out["result"]


def test_timeout_on_the_main_thread():
    r = Executor(timeout=1).run("while True:\n    pass")
    assert r["error"] == "TimeoutError: step exceeded 1s"


def test_timeout_on_a_worker_thread():
    r = in_thread(lambda: Executor(timeout=1).run("while True:\n    pass"))
    assert r["error"] == "TimeoutError: step exceeded 1s"


def test_normal_steps_on_a_worker_thread():
    def run():
        ex = Executor(timeout=1)
        a = ex.run("x = 21\nprint(x * 2)")
        b = ex.run("print(1 / 0)")
        time.sleep(1.5)  # past the first steps' time limits: no stray timeout may arrive
        c = ex.run("print(x)")
        return a, b, c

    a, b, c = in_thread(run)
    assert (a["output"], a["error"]) == ("42\n", None)
    assert "ZeroDivisionError" in b["error"]
    assert (c["output"], c["error"]) == ("21\n", None)
