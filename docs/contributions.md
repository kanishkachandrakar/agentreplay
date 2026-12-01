# Contributions

Who built what, from `git log` and [CHANGES.md](../CHANGES.md). KC = Kanishka Chandrakar, SR = Shreya Rathi.
A row's person is the commit author. A "?" means the commit history doesn't settle who did the work. For example, the Colab runs were committed by one person but the notebook was written for the other to run, and some decisions in CHANGES.md may have been made jointly. Merge commits are left out.

| Date | Person | Item |
|---|---|---|
| 2026-11-06 | KC | Repo created; README header fix |
| 2026-11-06 | KC | Starter code: worker agent (`agentreplay/agent.py`), data loading and dev/held-out split by CSV (`data.py`), executor, scoring, `scripts/run_pilot.py`, `notebooks/pilot.ipynb` |
| 2026-11-06 | KC? | Decision to use the public DABench dev set (257 questions, 52 CSVs), split 77 dev / 180 held-out by CSV (row added by KC; the decision may have been joint) |
| 2026-11-06 | KC | Pilot run (qwen3:8b, 38% failure rate on 50 dev questions) and worker model freeze; pilot notebook updated in Colab |
| 2026-11-06 | KC | Replay from a repaired step (`agentreplay/replay.py`) with tests; error-message cap; pandas pin |
| 2026-11-12 | SR | Restart and error-only baselines (`agentreplay/baselines.py`, `scripts/run_baselines.py`, `notebooks/baselines.ipynb`) with tests; Qwen3 retry sampling |
| 2026-11-12 | SR | Labeling guide (`docs/labeling_guide.md`), label sheet template, `scripts/agreement.py`, `scripts/show_trace.py`, label tests |
| 2026-11-12 | SR | Baselines run on the 19 failed dev runs (restart x5, error-only x3, Colab T4); results, baselines README, CHANGES rows |
| 2026-11-14 | KC | Diagnoser and repair (`agentreplay/diagnose.py`, `scripts/run_repair.py`), tests, `notebooks/diagnose.ipynb` |
| 2026-11-15 | KC? | Prompts v1 run on Colab: 14B forward diagnose/repair/replay; 14B backward and 8B forward diagnoses (results committed by KC; the notebook's instructions are written for SR to run) |
| 2026-11-15 | KC | `scripts/inspect_repair.py`; TA feedback table (`docs/ta_feedback.md`); prompt log (`docs/prompt_log.md`); README sections on audience, hypotheses and scope; `.env.example` |
| 2026-11-15 | KC | Dev answer key (`labels/dev_key.csv`) and `scripts/localization.py`; key labels drafted by Claude and checked by KC (per the commit message) |
| 2026-11-15 | KC | Prompts v2: FINAL and data-loading rules, no-op guard, deterministic checks (`agentreplay/checks.py`), answer-format check in `run_repair` |
| 2026-11-15 | KC? | Prompts v2 and v3 Colab runs (results committed by KC; who ran them is not recorded) |
| 2026-11-15 | KC | Prompts v3: format-only routing (`format_only_failure`, `format_route`), `format_fix`; v3 results and error analysis in the prompt log |
| 2026-11-15 | KC? | Prompt freeze rule and freeze at tag `prompts-v3-frozen` (row added by KC; the rule may have been agreed jointly); Ollama token-count check |
| 2026-11-17 | SR | Teacher-restart baseline; format check on baseline outputs (`scripts/format_check_baselines.py`); `run_pilot.py` held-out split, resume and ID check; `notebooks/heldout_and_teacher.ipynb`; tests |
| 2026-11-18 | SR | Held-out worker run (180 questions, 50 failures), teacher-restart and format-check results, README and CHANGES rows |
| 2026-11-23 | SR | Practice labels for tasks 759, 649, 252, 643, 419 (`labels/labels_SR.csv`) |
| 2026-11-25 | KC | `vote()` interface stub and skipped test (`agentreplay/voting.py`) |
| 2026-11-25 | KC | LangGraph repair loop (`agentreplay/graph.py`, langgraph pin), harm mode with neutral prompts (harm-v1), `scripts/run_graph.py`, README diagram, CHANGES rows |
| 2026-11-25 | KC | Demo latency on a laptop (`scripts/demo_latency.py`, `docs/demo_latency.md`) |
| 2026-11-30 | SR | `vote()` implementation (2 of 3; NONE and invalid abstain), `localization.py` reports `vote()`, tests |
| 2026-12-01 | KC | `run_graph.py --harm_sample` (seeded sample of correct runs for held-out harm mode), `notebooks/graph.ipynb`, CHANGES fixes, this file |
