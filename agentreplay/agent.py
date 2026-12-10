"""Worker agent: an LLM that solves a DABench question by writing Python, step by step.

Every step is logged to a structured trace (thought, code, output, error), which is what
the diagnosers will read later. Gold answers are never given to the model.
"""
import re
import time
from urllib.parse import urlparse

import requests

from .executor import Executor

SYSTEM_PROMPT = """You are a data analyst. Solve the task by writing Python code.
The CSV file is at: {csv_path}
pandas, numpy, scipy and scikit-learn are available.

Rules:
- Work in small steps. In each reply, write a short thought, then ONE ```python code block.
- Always print() the values you need to see. You will receive the printed output.
- Variables persist between steps.
- When you have the answer, reply with no code block and a line starting with
  FINAL ANSWER: followed by the answer in exactly the required format."""

USER_PROMPT = """Question: {question}
Constraints: {constraints}
Required answer format: {format}"""

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
FINAL_RE = re.compile(r"FINAL ANSWER:\s*(.*)", re.DOTALL | re.IGNORECASE)


NGROK_DOMAINS = ("ngrok-free.app", "ngrok-free.dev", "ngrok.app", "ngrok.dev", "ngrok.io")


def ollama_headers(host):
    """Extra HTTP headers for an Ollama host. An ngrok URL (the demo's tunnel to Colab) gets
    ngrok-skip-browser-warning, so ngrok's free-tier browser warning page doesn't block API calls.
    Any other host gets none, so local and Colab runs send exactly what they did before."""
    name = (urlparse(host if "://" in host else "http://" + host).hostname or "").lower()
    if any(name == d or name.endswith("." + d) for d in NGROK_DOMAINS):
        return {"ngrok-skip-browser-warning": "true"}
    return {}


class OllamaLLM:
    """Minimal client for a local Ollama server (no API key).

    keep_alive (e.g. "60m"), if set, is sent with every request so Ollama keeps the model loaded that
    long after it (the demo sets it). None sends nothing, as in every evaluated run, so the server's
    default applies."""

    def __init__(self, model="qwen3:8b", host="http://localhost:11434", temperature=0.0,
                 num_ctx=8192, seed=0, keep_alive=None):
        self.model, self.host, self.keep_alive = model, host, keep_alive
        self.options = {"temperature": temperature, "num_ctx": num_ctx, "seed": seed}

    def chat(self, messages):
        body = {"model": self.model, "messages": messages, "stream": False, "think": False, "options": self.options}
        if self.keep_alive is not None:
            body["keep_alive"] = self.keep_alive
        r = requests.post(
            f"{self.host}/api/chat",
            json=body,
            headers=ollama_headers(self.host),
            timeout=600,
        )
        r.raise_for_status()
        data = r.json()
        usage = {"prompt_tokens": data.get("prompt_eval_count", 0),
                 "completion_tokens": data.get("eval_count", 0)}
        return data["message"]["content"], usage


def _strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def run_agent(task, llm, max_steps=8, timeout=60):
    """Run the worker on one task and return its trace (a plain dict, JSON-serialisable)."""
    messages = initial_messages(task)
    trace = new_trace(task, llm)
    t0 = time.time()
    continue_agent(llm, messages, Executor(timeout=timeout), trace, start_step=0, max_steps=max_steps)
    trace["seconds"] = round(time.time() - t0, 1)
    return trace


NUDGE = "Write one ```python code block, or give the FINAL ANSWER."


def initial_messages(task):
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(csv_path=task["csv_path"])},
        {"role": "user", "content": USER_PROMPT.format(**task)},
    ]


def new_trace(task, llm):
    return {"task_id": task["id"], "file_name": task["file_name"], "level": task["level"],
            "concepts": task["concepts"], "model": llm.model, "steps": [],
            "final_answer": None, "stop_reason": None, "tokens": 0}


def feedback_message(result):
    text = f"Output:\n{result['output'] or '(no output)'}"
    if result["error"]:
        text += f"\nError:\n{result['error']}"
    return {"role": "user", "content": text}


def continue_agent(llm, messages, ex, trace, start_step, max_steps, on_step=None):
    """Run the agent loop from `start_step` until it answers or reaches `max_steps` total steps.

    Used both for fresh runs (start_step=0) and for replay after a repaired step.
    on_step(step), if given, is called with each step's record as soon as it is logged (the demo).
    """
    for i in range(start_step, max_steps):
        reply, usage = llm.chat(messages)
        reply = _strip_think(reply)
        trace["tokens"] += usage["prompt_tokens"] + usage["completion_tokens"]
        messages.append({"role": "assistant", "content": reply})

        code_match = CODE_RE.search(reply)
        final_match = FINAL_RE.search(reply)
        if final_match and not code_match:
            trace["final_answer"] = final_match.group(1).strip()
            trace["stop_reason"] = "answered"
            return trace
        if not code_match:
            trace["steps"].append({"step": i, "thought": reply, "code": None, "output": "", "error": None})
            if on_step:
                on_step(trace["steps"][-1])
            messages.append({"role": "user", "content": NUDGE})
            continue

        code = code_match.group(1)
        result = ex.run(code)
        thought = reply[: code_match.start()].strip()
        trace["steps"].append({"step": i, "thought": thought, "code": code, **result})
        if on_step:
            on_step(trace["steps"][-1])
        messages.append(feedback_message(result))
    trace["stop_reason"] = "max_steps"
    return trace
