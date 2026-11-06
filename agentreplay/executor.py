"""Run agent-written Python in a fresh namespace per task, capturing output and errors.

A fresh executor = a clean environment. Later, replay will re-run the unchanged prefix
of a trace in a new executor before running the repaired step.
"""
import contextlib
import io
import signal
import traceback


class StepTimeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise StepTimeout()


class Executor:
    def __init__(self, workdir=None, timeout=60, max_output=4000):
        self.ns = {"__name__": "__agent__"}
        self.timeout = timeout
        self.max_output = max_output
        self.workdir = workdir

    def run(self, code):
        """Execute one code block. Returns dict(output, error)."""
        buf = io.StringIO()
        error = None
        old = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(self.timeout)
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(code, "<agent-step>", "exec"), self.ns)
        except StepTimeout:
            error = f"TimeoutError: step exceeded {self.timeout}s"
        except BaseException as e:  # noqa: BLE001 - agent code can raise anything
            frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "<agent-step>"]
            where = f"line {frames[-1].lineno}: " if frames else ""
            error = where + "".join(traceback.format_exception_only(type(e), e)).strip()
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        return {"output": self._cap(buf.getvalue(), self.max_output),
                "error": self._cap(error, 1000) if error else None}

    @staticmethod
    def _cap(text, limit):
        if len(text) <= limit:
            return text
        return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"
