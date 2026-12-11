# Contributions

Who built what, from `git log` and [CHANGES.md](../CHANGES.md), up to 2026-12-11. KC = Kanishka Chandrakar, SR = Shreya Rathi.
A row's person is the commit author, except where the row says otherwise. Merge commits are left out.

| Date | Person | Item |
|---|---|---|
| 2026-11-06 | KC | Repo created; README header fix |
| 2026-11-06 | KC | Starter code: worker agent (`agentreplay/agent.py`), data loading and dev/held-out split by CSV (`data.py`), executor, scoring, `scripts/run_pilot.py`, `notebooks/pilot.ipynb` |
| 2026-11-06 | KC | Decision to use the public DABench dev set (257 questions, 52 CSVs), split 77 dev / 180 held-out by CSV |
| 2026-11-06 | KC | Pilot run (qwen3:8b, 38% failure rate on 50 dev questions) and worker model freeze; pilot notebook updated in Colab |
| 2026-11-06 | KC | Replay from a repaired step (`agentreplay/replay.py`) with tests; error-message cap; pandas pin |
| 2026-11-12 | SR | Restart and error-only baselines (`agentreplay/baselines.py`, `scripts/run_baselines.py`, `notebooks/baselines.ipynb`) with tests; Qwen3 retry sampling |
| 2026-11-12 | SR | Labeling guide (`docs/labeling_guide.md`), label sheet template, `scripts/agreement.py`, `scripts/show_trace.py`, label tests |
| 2026-11-12 | SR | Baselines run on the 19 failed dev runs (restart x5, error-only x3, Colab T4); results, baselines README, CHANGES rows |
| 2026-11-14 | KC | Diagnoser and repair (`agentreplay/diagnose.py`, `scripts/run_repair.py`), tests, `notebooks/diagnose.ipynb` |
| 2026-11-15 | KC | Prompts v1 run on Colab: 14B forward diagnose/repair/replay; 14B backward and 8B forward diagnoses |
| 2026-11-15 | KC | `scripts/inspect_repair.py`; TA feedback table (`docs/ta_feedback.md`); prompt log (`docs/prompt_log.md`); README sections on audience, hypotheses and scope; `.env.example` |
| 2026-11-15 | KC | Dev answer key (`labels/dev_key.csv`) and `scripts/localization.py`; key labels drafted by Claude and checked by KC (per the commit message) |
| 2026-11-15 | KC | Prompts v2: FINAL and data-loading rules, no-op guard, deterministic checks (`agentreplay/checks.py`), answer-format check in `run_repair` |
| 2026-11-15 | KC | Prompts v2 and v3 Colab runs |
| 2026-11-15 | KC | Prompts v3: format-only routing (`format_only_failure`, `format_route`), `format_fix`; v3 results and error analysis in the prompt log |
| 2026-11-15 | KC | Prompt freeze rule and freeze at tag `prompts-v3-frozen`; Ollama token-count check |
| 2026-11-17 | SR | Teacher-restart baseline; format check on baseline outputs (`scripts/format_check_baselines.py`); `run_pilot.py` held-out split, resume and ID check; `notebooks/heldout_and_teacher.ipynb`; tests |
| 2026-11-18 | SR | Held-out worker run (180 questions, 50 failures), teacher-restart and format-check results, README and CHANGES rows |
| 2026-11-23 | SR | Practice labels for tasks 759, 649, 252, 643, 419 (`labels/labels_SR.csv`) |
| 2026-11-25 | KC | `vote()` interface stub and skipped test (`agentreplay/voting.py`) |
| 2026-11-25 | KC | LangGraph repair loop (`agentreplay/graph.py`, langgraph pin), harm mode with neutral prompts (harm-v1), `scripts/run_graph.py`, README diagram, CHANGES rows |
| 2026-11-25 | KC | Demo latency on a laptop (`scripts/demo_latency.py`, `docs/demo_latency.md`) |
| 2026-11-30 | SR | `vote()` implementation (2 of 3; NONE and invalid abstain), `localization.py` reports `vote()`, tests |
| 2026-12-01 | KC | `run_graph.py --harm_sample` (seeded sample of correct runs for held-out harm mode), `notebooks/graph.ipynb`, CHANGES fixes, this file |
| 2026-12-01 | KC | Ollama 0.40.16 pinned in the notebooks; `run_graph.py --extend_from` (cap 3 extends cap 1); cost per task (seconds, LLM calls, tool calls) in `run_graph` and the baseline format check |
| 2026-12-01 | KC | `scripts/analyze.py` loaders, cost table and within-3 rows; `data/README.md` (source, licenses, split); dev oracle cap 1 with voting (10/19) |
| 2026-12-02 | KC | Demo backend (`demo/backend.py`), saved demo states and `demo/sample_inputs.json`; replay `on_step` hook; task 759 checked by hand |
| 2026-12-02 | KC | Held-out repair loop runs: oracle cap 1 (11/50), cap 3 (12/50), harm cap 1 on 50 failed + 50 correct runs (0 broken); README results |
| 2026-12-02 | SR | Labeling guide v1.0; held-out option for the baselines and format check, `notebooks/heldout_baselines.ipynb`; held-out baseline rows and summaries |
| 2026-12-03 | KC | Streamlit demo (`demo/app.py`), `notebooks/demo_server.ipynb` (ngrok, then Cloudflare), demo traces; demo dry run on a Colab T4 (`docs/demo_latency.md`); README Demo setup and Run the demo |
| 2026-12-04 | Both | Blind labels of the 50 held-out failures (the 14 disagreements adjudicated into `labels/final.csv` by SR) |
| 2026-12-04 | KC | Label agreement (kappa 0.846 step, 0.648 category); `scripts/rq.py` (RQ2, RQ3); `run_graph.py --no_format_check` and the format-check ablation (9/50); `scripts/run_oracle_step.py` |
| 2026-12-04 | SR | Final held-out labels file; RQ1 statistics, tables and figures in `scripts/analyze.py` |
| 2026-12-06 | KC | Oracle-step ablation on held-out (15/50 at the labeled step); `results/tables/rq3.csv` rerun |
| 2026-12-08 | SR | Repo cleanup, README tutorial (fresh clone), `docs/demo_recording.md`, `scripts/error_analysis.py` with tests |
| 2026-12-08 | KC | Notebooks: stop clearly if zstd or Ollama is missing |
| 2026-12-09 – 2026-12-10 | KC | Demo warm-up: `keep_alive` on every call, 8B first and 14B last, Keep warm toggle |
| 2026-12-11 | SR | Backup demo video (575 full, 643 fast); this file and `docs/ta_feedback.md` brought up to date |

## Report, slides and demo
These are not in git, so they follow our Dec 1 project plan (*AgentReplay: plan to Dec 7*).

| Item | Person |
|---|---|
| Initial proposal, TA meeting, final proposal | Both |
| Practice labels on 5 dev tasks; blind labels of the 50 held-out failures | Both |
| Agreement and adjudication into `labels/final.csv` | SR |
| RQ1 tables and figures | SR |
| RQ2, RQ3 and the ablations | KC |
| Slides: problem and method (1–6) | KC |
| Slides: evaluation and results (7–14) | SR |
| Report: introduction, related work, method, TA feedback; merge and number check | KC |
| Report: experiments, results, analysis, limitations, AI-use note | SR |
| Live demo and rehearsal | KC |
| Backup demo recording | SR |
| Repo cleanup, README tutorial, fresh-clone test | SR |
