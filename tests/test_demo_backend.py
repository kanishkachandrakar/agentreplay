"""Smoke tests for demo/backend.py with fake models. No GPU, Ollama or dataset needed.

Run from the repo root:  python -m pytest tests -q
"""
import json

import pytest
import requests

from agentreplay import graph as g
from demo import backend
from tests.test_diagnose import GOLD, NoCalls, ScriptedLLM, failed_trace, task  # noqa: F401  (fixture)
from tests.test_graph import FIX_RIGHT, Worker, fake_vote, models

FULL_PHASES = ["diagnose", "diagnose", "diagnose", "vote", "repair", "replay", "replay", "replay", "check", "end"]


def run(task, mode, **kw):
    events = []
    result = backend.run_live(task["id"], mode, events.append, task=task, trace=failed_trace(task), **kw)
    return result, events


def test_full_mode_events_in_order(task):
    m = models({1: ScriptedLLM([FIX_RIGHT])})
    result, events = run(task, "full", models=m)
    assert result["ok"] and result["status"] == "recovered" and result["events"] == events
    assert [e["phase"] for e in events] == FULL_PHASES
    assert all(set(e) == {"phase", "status", "seconds", "payload"} for e in events)
    assert [e["status"] for e in events if e["phase"] == "replay"] == ["step", "step", "done"]
    d = events[0]["payload"]
    assert (d["faulty_step"], d["category"], d["reason"], d["saved"]) == (1, "comprehension", "r", False)
    assert events[3]["payload"]["decision"] == 1 and events[3]["payload"]["saved"] is False
    assert events[4]["payload"]["kind"] == "code" and "9 / 5 + 32" in events[4]["payload"]["repaired_code"]
    steps = [e["payload"] for e in events if e["status"] == "step"]
    assert [(s["step"], s["kind"]) for s in steps] == [(0, "rerun"), (1, "repaired")]
    check = events[8]["payload"]
    assert (check["correct"], check["bucket"], check["final_answer"]) == (True, "code", f"@mean_f[{GOLD}]")
    assert events[-1]["payload"]["recovered"] is True


def test_format_fix_gets_its_own_repair_replay_check(task):
    t1 = ScriptedLLM([FIX_RIGHT, f"FINAL ANSWER: @mean_f[{GOLD}]"])
    result, events = run(task, "full", models=models({1: t1}, worker=Worker(brackets=False)))
    assert result["status"] == "recovered"
    tail = [(e["phase"], e["status"]) for e in events[4:]]
    assert tail == [("repair", "done"), ("replay", "step"), ("replay", "step"), ("replay", "done"),
                    ("check", "done"), ("repair", "done"), ("replay", "done"), ("check", "done"), ("end", "done")]
    assert events[8]["payload"]["format_fix_due"] is True
    fmt = events[9]["payload"]
    assert fmt["format_fix"] is True and fmt["repaired_answer"] == f"@mean_f[{GOLD}]"
    assert events[-2]["payload"]["bucket"] == "final_answer"


def save_state(path, task):
    """A finished full-mode state, saved the way run_graph saves it (no task or trace). The diagnoses
    have no seconds, like the committed demo/saved states (that run predates the seconds field)."""
    s = g.run_task(task, failed_trace(task), models({1: ScriptedLLM([FIX_RIGHT])}), "oracle", attempt_cap=1)
    s["diagnoses"] = [{k: v for k, v in d.items() if k != "seconds"} for d in s["diagnoses"]]
    path.write_text(json.dumps({k: v for k, v in s.items() if k not in ("task", "trace")}))
    return s


def test_fast_mode_uses_saved_diagnoses_and_vote(task, tmp_path):
    saved = save_state(tmp_path / f"task_{task['id']}.json", task)
    no_diagnosers = g.Models(diagnosers=[(NoCalls(), "forward"), (NoCalls(), "backward"), (NoCalls(), "forward")],
                             teacher=lambda n: ScriptedLLM([FIX_RIGHT]), worker=Worker(),
                             vote=lambda ds: pytest.fail("fast mode must use the saved vote"))
    result, events = run(task, "fast", models=no_diagnosers, saved_dir=str(tmp_path))
    assert result["ok"] and result["status"] == "recovered"
    assert [e["phase"] for e in events] == FULL_PHASES
    assert all(e["payload"]["saved"] for e in events[:4])
    assert [e["payload"]["faulty_step"] for e in events[:3]] == [d["faulty_step"] for d in saved["diagnoses"]]
    assert events[3]["payload"]["votes"] == saved["vote"]["votes"]
    assert "saved" not in events[4]["payload"] and events[8]["payload"]["correct"] is True


def test_fast_mode_without_a_saved_file_is_an_error_event(task, tmp_path):
    result, events = run(task, "fast", models=models({}), saved_dir=str(tmp_path))
    assert not result["ok"] and [(e["phase"], e["status"]) for e in events] == [("setup", "error")]
    assert "No saved diagnoses" in events[0]["payload"]["message"]


class DropsOllama:
    model = "qwen3:8b"

    def chat(self, messages):
        raise requests.ConnectionError("connection refused")


def test_ollama_dropping_mid_run_is_an_error_event(task):
    m = models({1: ScriptedLLM([FIX_RIGHT])}, worker=DropsOllama())
    result, events = run(task, "full", models=m)
    assert not result["ok"] and result["status"] == "error"
    assert [(e["phase"], e["status"]) for e in events][-4:] == [("repair", "done"), ("replay", "step"), ("replay", "step"), ("replay", "error")]
    last = events[-1]
    assert last["status"] == "error" and "Lost the connection to Ollama" in last["payload"]["message"]


def refuse(*args, **kwargs):
    raise requests.ConnectionError("connection refused")


def test_ollama_down_message(monkeypatch):
    monkeypatch.setattr(requests, "get", refuse)
    chk = backend.check_ollama("http://localhost:1")
    assert chk["ok"] is False and "not reachable at http://localhost:1" in chk["message"]
    assert "ollama serve" in chk["message"]
    events = []
    result = backend.run_live(759, "full", events.append, host="http://localhost:1")
    assert not result["ok"] and len(events) == 1 and events[0]["payload"]["message"] == chk["message"]
    monkeypatch.setattr(requests, "post", refuse)
    assert backend.warmup("http://localhost:1")["ok"] is False


class Tags:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def test_check_ollama_ids(monkeypatch):
    def tags(digests):
        def get(url, timeout, headers=None):
            if url.endswith("/api/version"):
                return Tags({"version": "0.40.16"})
            return Tags({"models": [{"name": n, "digest": d} for n, d in digests.items()]})
        return get

    frozen = {"qwen3:8b": "500a1f067a9f" + "0" * 52, "qwen3:14b": "bdbd181c33f2" + "0" * 52}
    monkeypatch.setattr(requests, "get", tags(frozen))
    chk = backend.check_ollama("http://h:1")
    assert chk["ok"] and chk["models"] == {"qwen3:8b": "500a1f067a9f", "qwen3:14b": "bdbd181c33f2"}
    monkeypatch.setattr(requests, "get", tags({**frozen, "qwen3:14b": "ffff" * 16}))
    chk = backend.check_ollama("http://h:1")
    assert not chk["ok"] and "frozen ID is bdbd181c33f2" in chk["message"]
    monkeypatch.setattr(requests, "get", tags({"qwen3:8b": frozen["qwen3:8b"]}))
    assert "ollama pull qwen3:14b" in backend.check_ollama("http://h:1")["message"]


def test_host_and_traces_from_the_environment(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("AGENTREPLAY_TRACES", raising=False)
    assert backend.ollama_host() == "http://localhost:11434"
    assert backend.traces_dir() == backend.TRACES_DIR and backend.TRACES_DIR.endswith("demo/traces")
    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.5:11434/")
    monkeypatch.setenv("AGENTREPLAY_TRACES", "/drive/traces")
    assert backend.ollama_host() == "http://10.0.0.5:11434" and backend.traces_dir() == "/drive/traces"



def test_sample_inputs_have_saved_states():
    with open("demo/sample_inputs.json") as f:
        samples = json.load(f)["tasks"]
    assert [s["task_id"] for s in samples] == [575, 643, 759]  # 575 first: the default
    for s in samples:
        saved = backend.load_saved(s["task_id"])
        assert s["description"] and saved["vote"]["decision"] is not None and len(saved["diagnoses"]) == 3


def test_missing_trace_message_names_the_folder_and_the_fix(task, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTREPLAY_TRACES", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"No trace_1\.json in .*AGENTREPLAY_TRACES"):
        backend.load_trace(task)


class Captured:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


@pytest.mark.parametrize("host, ngrok", [
    ("https://ab12-34-56.ngrok-free.app", True),
    ("https://demo.ngrok-free.dev", True),
    ("https://x.ngrok.io/", True),
    ("http://localhost:11434", False),
    ("localhost:11434", False),
    ("https://abc.trycloudflare.com", False),
    ("https://ngrok-free.app.evil.example", False),
])
def test_ngrok_header_only_for_ngrok_hosts(monkeypatch, host, ngrok):
    from agentreplay.agent import OllamaLLM, ollama_headers
    from agentreplay.baselines import check_model
    want = {"ngrok-skip-browser-warning": "true"} if ngrok else {}
    assert ollama_headers(host) == want
    sent = []

    def post(url, json, headers, timeout):
        sent.append(headers)
        return Captured({"message": {"content": "OK"}})

    def get(url, timeout, headers=None):
        sent.append(headers)
        if url.endswith("/api/version"):
            return Captured({"version": "0.40.16"})
        return Captured({"models": [{"name": "qwen3:8b", "digest": "500a1f067a9f" + "0" * 52}]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    OllamaLLM(host=host).chat([{"role": "user", "content": "hi"}])
    check_model("qwen3:8b", "500a1f067a9f", host)
    assert sent == [want] * 3  # the chat call, /api/tags and /api/version


def capture_posts(monkeypatch):
    sent = []

    def post(url, json, headers, timeout):
        sent.append((url, json))
        return Captured({"message": {"content": "OK"}})

    monkeypatch.setattr(requests, "post", post)
    return sent


def test_warmup_8b_first_14b_last_with_keep_alive(monkeypatch):
    sent = capture_posts(monkeypatch)
    w = backend.warmup("http://h:1")
    assert w["ok"] and list(w["seconds"]) == ["qwen3:8b", "qwen3:14b"]
    assert [b["model"] for _, b in sent] == ["qwen3:8b", "qwen3:14b"]  # the 14B is left loaded
    assert all(b["keep_alive"] == "60m" for _, b in sent)
    assert sent[1][1]["options"]["num_ctx"] == g.TEACHER_CTX  # as the loop calls it: no reload


def test_keep_warm_is_a_one_token_14b_prompt(monkeypatch):
    sent = capture_posts(monkeypatch)
    p = backend.keep_warm("http://h:1")
    assert p["ok"] and "qwen3:14b answered" in p["message"]
    (url, body), = sent
    assert url == "http://h:1/api/chat" and body["model"] == "qwen3:14b" and body["keep_alive"] == "60m"
    assert body["options"]["num_predict"] == 1 and body["options"]["num_ctx"] == g.TEACHER_CTX
    monkeypatch.setattr(requests, "post", refuse)
    p = backend.keep_warm("http://h:1")
    assert not p["ok"] and "failed" in p["message"]


def test_every_live_model_call_sends_keep_alive_but_evaluated_runs_do_not(monkeypatch):
    from scripts.run_graph import make_models
    sent = capture_posts(monkeypatch)
    m = backend.live_models("http://h:1")
    llms = [llm for llm, _ in m.diagnosers] + [m.worker, m.teacher(1), m.teacher(2)]
    for llm in llms:
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(sent) == 6 and all(b["keep_alive"] == "60m" for _, b in sent)
    assert sent[-1][1]["options"]["temperature"] > 0  # attempt 2 keeps its retry sampling
    sent.clear()
    e = make_models("http://h:1")
    for llm in [llm for llm, _ in e.diagnosers] + [e.worker, e.teacher(1)]:
        llm.chat([{"role": "user", "content": "hi"}])
    assert sent and all("keep_alive" not in b for _, b in sent)  # the frozen pipeline's requests are unchanged
