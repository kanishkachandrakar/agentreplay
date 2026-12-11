# TA feedback on the proposal

How we addressed each point of the TA's feedback. The final report has the same table, with
pointers to the sections that give the evidence.

| Feedback | How we addressed it | Status |
|---|---|---|
| "Idea is sound" | No action needed. | — |
| "Solve the infinite regress problem" | No LLM verdict is final. Every check ends in a non-LLM signal: the Python interpreter (a repaired step runs or raises), the deterministic DABench scorer (the replayed answer is right or wrong), or human labels whose reliability is measured with Cohen's kappa (`docs/labeling_guide.md`, `scripts/agreement.py`). Repair is triggered only by scorer-marked failures; this oracle assumption is stated in the README. | Done. Both authors labeled all 50 held-out failures blind: kappa 0.846 on the faulty step, 0.648 on the category; 14 disagreements adjudicated into `labels/final.csv`. |
| "Look into orchestration frameworks" | A LangGraph state graph for diagnose → vote → repair → replay → check, with a recursion limit and a cap on repair attempts (1 primary, 3 upper bound) so the loop always ends (`agentreplay/graph.py`). `scripts/run_graph.py` runs the same node functions phase by phase for evaluation; the demo runs the graph itself. | Done (2026-11-25). Held-out runs: cap 1 recovers 11/50, cap 3 recovers 12/50. |
| "Student-teacher models" | The frozen `qwen3:8b` is the worker (student); `qwen3:14b` is the teacher that diagnoses and repairs. A teacher-restart baseline (the 14B solving the task from scratch) tests whether gains come from the trace or from the stronger model alone. | Done. Teacher-restart recovers 15/50 at one attempt and 23/50 within three; no difference with AgentReplay is significant after Holm correction. |
| "Multi-agent beyond simple supervision" | Three diagnosers (8B forward, 14B forward, 14B backward) vote 2-of-3 on the faulty step before any repair; the vote can abstain (`agentreplay/voting.py`). RQ2 compares each diagnoser and the vote with the human labels. | Done. Faulty-step accuracy: 14B forward 36%, 14B backward 36%, 8B forward 52%, vote 38% (abstains on 16 of 50). The vote did not beat the 8B diagnoser alone. |
| "Transfer learning" | Stretch goal: few-shot examples from the Who&When failure-attribution dataset in the diagnosis prompt, or a QLoRA-tuned 8B diagnoser. | Not attempted. The time went to blind double labeling of the held-out failures, which RQ2 and the error analysis depend on. Our labels are the test set, so training on them would leak it; this stays future work with outside data. |

Last updated: 2026-12-11.
