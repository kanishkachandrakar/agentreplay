"""Load InfiAgent-DABench (public dev set) and make CSV-grouped dev/held-out splits."""
import hashlib
import json
import os
import subprocess

REPO_URL = "https://github.com/InfiAgent/InfiAgent.git"
DATA_SUBDIR = os.path.join("examples", "DA-Agent", "data")


def download(root="data"):
    """Clone InfiAgent once and return the path to its DABench data folder.

    InfiAgent's code is Apache-2.0; the DABench data is CC BY-NC 4.0 (see data/README.md)."""
    clone = os.path.join(root, "InfiAgent")
    if not os.path.isdir(clone):
        os.makedirs(root, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, clone], check=True)
    return os.path.join(clone, DATA_SUBDIR)


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load(data_dir):
    """Return a list of questions, each with its gold answers and absolute CSV path."""
    questions = _read_jsonl(os.path.join(data_dir, "da-dev-questions.jsonl"))
    labels = {x["id"]: dict(x["common_answers"]) for x in _read_jsonl(os.path.join(data_dir, "da-dev-labels.jsonl"))}
    tables = os.path.join(data_dir, "da-dev-tables")
    for q in questions:
        q["gold"] = labels[q["id"]]
        q["csv_path"] = os.path.abspath(os.path.join(tables, q["file_name"]))
    return questions


def split_of(file_name, dev_fraction=0.25, salt="agentreplay-v1"):
    """Deterministic split by CSV file, so questions on the same CSV never cross splits."""
    h = int(hashlib.sha256((salt + file_name).encode()).hexdigest(), 16)
    return "dev" if (h % 1000) / 1000 < dev_fraction else "heldout"


def splits(questions, dev_fraction=0.25):
    out = {"dev": [], "heldout": []}
    for q in questions:
        out[split_of(q["file_name"], dev_fraction)].append(q)
    return out
