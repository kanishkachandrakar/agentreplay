# Data

## Source
[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent/tree/main/examples/DA-Agent) (Hu et al.,
*InfiAgent-DABench: Evaluating Agents on Data Analysis Tasks*, ICML 2024,
[arXiv:2401.05507](https://arxiv.org/abs/2401.05507)). Only its public dev set is used: the test set is
not public (CHANGES.md, 2026-11-06). The files are in `examples/DA-Agent/data/` of the InfiAgent repository:

| File | Contents |
|---|---|
| `da-dev-questions.jsonl` | 257 questions: id, question, constraints, answer format, `file_name`, level (easy / medium / hard) |
| `da-dev-labels.jsonl` | the gold answers (`common_answers`) for the same 257 ids |
| `da-dev-tables/` | 68 CSV files, 52 of which are used by the questions |

## License
The InfiAgent repository's README gives two licenses:
- **Code:** Apache-2.0 (the repository's `LICENSE` file).
- **Data:** CC BY-NC 4.0, so non-commercial use only, with attribution.

This repo does not redistribute the dataset: it is cloned at runtime and git-ignored. Cite the paper
above when reporting results.

## How `data.download()` fetches it
[agentreplay/data.py](../agentreplay/data.py):
- `download(root="data")` runs `git clone --depth 1 https://github.com/InfiAgent/InfiAgent.git data/InfiAgent`
  once (if `data/InfiAgent/` doesn't exist yet) and returns `data/InfiAgent/examples/DA-Agent/data`.
- `load(data_dir)` reads the questions, attaches each question's gold answers as `q["gold"]` (from
  `common_answers`) and the absolute path of its CSV as `q["csv_path"]`.

The clone is not pinned to a commit. The copy used for this project is at InfiAgent commit `3d6c4a7`
(2025-05-29). If upstream changes the data, a fresh clone could differ; check with
`git -C data/InfiAgent log -1`.

## Dev / held-out split
Questions are split **by CSV file**, so questions on the same table never land in different splits
(`split_of` in data.py):

```
h = int(sha256("agentreplay-v1" + file_name).hexdigest(), 16)
dev  if (h % 1000) / 1000 < 0.25   else  heldout
```

- Salt `agentreplay-v1`, dev fraction 0.25 (of CSV files, by hash, not exactly 25% of questions).
- Result: **dev 77 questions on 18 CSVs** (26 easy, 26 medium, 25 hard) and **held-out 180 questions
  on 34 CSVs** (56 easy, 61 medium, 63 hard).
- Dev is for the pilot, baselines tuning and prompt tuning. Held-out is for the final evaluation
  only. Scripts refuse the held-out split unless asked for explicitly, and some refuse it entirely
  (run_baselines.py today).

The split is deterministic, so it needs no stored file. Changing the salt or the fraction changes
both splits.

## What is committed and what is git-ignored
| Path | In git? | Why |
|---|---|---|
| `data/InfiAgent/` (the clone: questions, labels, CSVs) | ignored | not ours to redistribute (CC BY-NC 4.0); fetched by `download()` |
| `data/.gitkeep`, `data/README.md` | committed | |
| `results/**/trace_*.json` (worker, replay and baseline traces) | ignored | large, and they quote the CSV data; they live in Google Drive. Held-out traces also stay out of the repo so labeling stays blind |
| `results/**/summary.json`, `run_config.json`, `*.jsonl` rows, `outcomes.jsonl` | committed | the numbers the README and the analysis are built from |
| `labels/dev_key.csv` | committed | the dev answer key for prompt tuning |
| `labels/labels_*.csv` | ignored by default | annotators' sheets; a sheet is committed on purpose with `git add -f` (e.g. `labels_SR.csv`) |
