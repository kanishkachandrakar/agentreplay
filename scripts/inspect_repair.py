"""Inspect a diagnose/repair run: diagnoser agreement, what the code repairs did, one task in detail.

Usage (from the repo root):
    python -m scripts.inspect_repair --traces_dir <pilot trace_<id>.json folder> \
        --replays_dir <run>/qwen3-14b_forward/replays [--task 759]
    python -m scripts.inspect_repair --version v2 --traces_dir <...> \
        --replays_dir <run>/qwen3-14b_forward_v2/replays --task 575 590 649 656

Reads the committed rows in --repair_dir, the pilot traces (original step code) and the replay
traces (repaired step output, worker steps after it). Prints only; changes nothing.
"""
import argparse
import collections
import json
import os

from agentreplay.checks import value_in_output
from agentreplay.scoring import extract

REPAIR_DIR = os.path.join("results", "repair", "qwen3-8b_20261106-0703")
DIAGNOSERS = ("qwen3-14b_forward", "qwen3-14b_backward", "qwen3-8b_forward")


def read_rows(path):
    with open(path) as f:
        return {r["task_id"]: r for r in map(json.loads, f) if r.get("harness_error") is None}


def read_json(path):
    with open(path) as f:
        return json.load(f)


def lines(code):
    return len([x for x in (code or "").splitlines() if x.strip()])


# ---- 1. agreement ------------------------------------------------------------------------------

def folders_for(version):
    """Diagnoser folder names; prompt versions after v1 have a _<version> suffix."""
    return tuple(f"{d}_{version}" for d in DIAGNOSERS) if version and version != "v1" else DIAGNOSERS


def agreement(repair_dir, folders=DIAGNOSERS):
    diags = {d: read_rows(os.path.join(repair_dir, d, "diagnoses.jsonl")) for d in folders}
    replays = read_rows(os.path.join(repair_dir, folders[0], "replays.jsonl"))
    print("1. Diagnoser agreement (faulty_step / category)\n")
    print(f"{'task':>5}  " + "  ".join(f"{d:<26}" for d in folders) + "  2of3  majority  recovered")
    agreed = agreed_recovered = 0
    for tid in replays:
        labels = [diags[d].get(tid, {}).get("faulty_step") for d in folders]
        cells = [f"{str(diags[d][tid]['faulty_step']):>5} {str(diags[d][tid]['category']):<20}"
                 if tid in diags[d] else f"{'-':<26}" for d in folders]
        top, n = collections.Counter(map(str, labels)).most_common(1)[0]
        ok = n >= 2 and top != "None"
        rec = replays[tid]["recovered"]
        agreed += ok
        agreed_recovered += ok and rec
        print(f"{tid:>5}  " + "  ".join(cells) + f"  {'yes' if ok else 'no':<4}  {top if ok else '-':<8}  {rec}")
    print(f"\nTasks where at least 2 of 3 agree on faulty_step: {agreed}/{len(replays)}")
    print(f"Of those, recovered by the 14B-forward repair: {agreed_recovered}/{agreed}")
    print(f"Recovered with no 2-of-3 agreement: "
          f"{sum(r['recovered'] for r in replays.values()) - agreed_recovered}")


# ---- 2. code repairs ---------------------------------------------------------------------------

def code_repairs(repair_dir, traces_dir, replays_dir, folders=DIAGNOSERS):
    replays = read_rows(os.path.join(repair_dir, folders[0], "replays.jsonl"))
    print("\n\n2. Code repairs\n")
    print(f"{'task':>5} {'step':>4} {'orig':>5} {'new':>4}  {'answer in repaired output':<26} "
          f"{'steps after':>11}  {'recovered':<9} flag")
    flagged = []
    for tid, row in replays.items():
        if row["repair_kind"] != "code":
            continue
        k = row["faulty_step"]
        original = read_json(os.path.join(traces_dir, f"trace_{tid}.json"))["steps"][k]["code"]
        new = read_json(os.path.join(replays_dir, f"trace_{tid}.json"))
        repaired = new["steps"][k]
        answer = extract(new.get("final_answer"))
        found = [value_in_output(v, repaired.get("output") or "") for v in answer.values()]
        has_all = bool(answer) and all(found)
        after = len(new["steps"]) - k - 1
        # One step solved it: the repaired step printed every answer value and the worker
        # answered without running any more code.
        one_step = has_all and after == 0
        if one_step:
            flagged.append(tid)
        shown = f"{sum(found)}/{len(found)} values" if answer else "(no parsable answer)"
        print(f"{tid:>5} {k:>4} {lines(original):>5} {lines(repaired['code']):>4}  {shown:<26} "
              f"{after:>11}  {str(row['recovered']):<9} {'SOLVED IN ONE STEP' if one_step else ''}")
    print(f"\nRepairs that look like they solved the whole task in one step: {len(flagged)} {flagged}")
    print("(line counts skip blank lines; 'steps after' counts worker code steps after the repair)")


# ---- 3. one task in detail ---------------------------------------------------------------------

def show_task(tid, traces_dir, replays_dir):
    old = read_json(os.path.join(traces_dir, f"trace_{tid}.json"))
    new = read_json(os.path.join(replays_dir, f"trace_{tid}.json"))
    k = new["repair"]["step"]
    print(f"\n\n3. Task {tid} in detail (diagnosis: step {k}, {new['diagnosis']['category']}: "
          f"{new['diagnosis']['reason']})")
    for s in old["steps"][:2]:
        print(f"\n--- original step {s['step']} code ---\n{(s['code'] or '(no code)').rstrip()}")
    print(f"\n--- original final answer ---\n{old.get('final_answer')}")
    print(f"\n--- repaired step {k} code ---\n{new['repair']['code'].rstrip()}")
    rep = new["steps"][k]
    print(f"\n--- repaired step {k} output ---\n{(rep.get('output') or '(no output)').rstrip()}")
    if rep.get("error"):
        print(f"--- error ---\n{rep['error']}")
    for s in new["steps"][k + 1:]:
        print(f"\n--- worker step {s['step']} ---")
        if s.get("thought"):
            print(f"[thought] {s['thought'].strip()}")
        print(f"[code]\n{(s['code'] or '(no code)').rstrip()}")
        print(f"[output]\n{(s.get('output') or '(no output)').rstrip()}")
        if s.get("error"):
            print(f"[error]\n{s['error']}")
    print(f"\n--- replay final answer ({new['stop_reason']}, {new['failure_type']}) ---\n{new['final_answer']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repair_dir", default=REPAIR_DIR)
    ap.add_argument("--traces_dir", required=True, help="folder with the pilot's trace_<id>.json")
    ap.add_argument("--replays_dir", default=None, help="default: <repair_dir>/<14B forward folder>/replays")
    ap.add_argument("--version", default="v1", help="prompt version of the folders to read (v1, v2, ...)")
    ap.add_argument("--task", type=int, nargs="+", default=[759])
    args = ap.parse_args()
    folders = folders_for(args.version)
    replays_dir = args.replays_dir or os.path.join(args.repair_dir, folders[0], "replays")
    agreement(args.repair_dir, folders)
    code_repairs(args.repair_dir, args.traces_dir, replays_dir, folders)
    for tid in args.task:
        show_task(tid, args.traces_dir, replays_dir)


if __name__ == "__main__":
    main()
