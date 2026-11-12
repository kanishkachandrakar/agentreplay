"""Print a trace in readable form for labeling: the task, its gold answer, then every step.

Usage (from the repo root):
    python -m scripts.show_trace path/to/trace_447.json
"""
import argparse
import json

from agentreplay import data


def render(trace, task):
    lines = [f"Task {trace['task_id']} ({trace.get('level')}) | model {trace.get('model')} | "
             f"stop: {trace.get('stop_reason')} | automatic type: {trace.get('failure_type')}",
             "", f"QUESTION:    {task['question']}", f"CONSTRAINTS: {task['constraints']}",
             f"FORMAT:      {task['format']}", f"GOLD:        {task['gold']}", f"CSV:         {task['csv_path']}"]
    for s in trace["steps"]:
        lines += ["", f"=== step {s['step']} " + "=" * 60]
        if s.get("thought"):
            lines += ["-- thought --", s["thought"]]
        if s.get("code") is None:
            lines.append("(no code block; the agent was nudged)")
            continue
        lines += ["-- code --", s["code"].rstrip(), "-- output --", (s.get("output") or "(no output)").rstrip()]
        if s.get("error"):
            lines += ["-- error --", s["error"]]
    lines += ["", "=" * 70, f"FINAL ANSWER: {trace.get('final_answer')}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    args = ap.parse_args()
    with open(args.trace) as f:
        trace = json.load(f)
    task = {q["id"]: q for q in data.load(data.download())}[trace["task_id"]]
    print(render(trace, task))


if __name__ == "__main__":
    main()
