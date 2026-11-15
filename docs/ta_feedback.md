# TA feedback on the proposal

How we address each point of the TA's feedback. Status is updated as the project moves; the
last update is noted under the table.

| Feedback | How we address it | Status |
|---|---|---|
| "Idea is sound" | No action needed. | — |
| "Solve the infinite regress problem" | No LLM verdict is final. Every check ends in a non-LLM signal: the Python interpreter (a repaired step runs or raises), the deterministic DABench scorer (the replayed answer is right or wrong), or human labels whose reliability is measured with Cohen's kappa (`docs/labeling_guide.md`, `scripts/agreement.py`). Repair is triggered only by scorer-marked failures; this oracle assumption is stated in the README. | In place: interpreter, scorer and labeling tools are built; human labels for evaluation come after the prompts freeze. |
| "Look into orchestration frameworks" | A LangGraph state graph for diagnose → repair → replay → check, with a recursion limit and a cap on repair attempts so the loop always ends. | In progress, due Nov 20. Not in the repo yet; `scripts/run_repair.py` runs the same steps as a plain single-attempt pipeline. |
| "Student-teacher models" | The frozen `qwen3:8b` is the worker (student); `qwen3:14b` is the teacher that diagnoses and repairs. RQ2 compares 8B self-diagnosis, one 14B teacher, and voting. | Teacher pipeline built and run on the 19 failed dev runs (`results/repair/`). |
| "Multi-agent beyond simple supervision" | Three diagnosers (8B forward, 14B forward, 14B backward) vote 2-of-3 on the faulty step before any repair. | Diagnoses from all three are on dev; voting itself is in progress. |
| "Transfer learning" | Stretch goal: few-shot examples from the Who&When failure-attribution dataset in the diagnosis prompt, and a QLoRA-tuned 8B diagnoser. | Not started. |

Last updated: 2026-11-15.
