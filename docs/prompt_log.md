# Prompt log

One entry per version of the diagnosis and repair prompts in `agentreplay/diagnose.py`. Each
entry says what changed, why, and what it did on the 19 failed dev runs. Prompts are tuned on
dev only and freeze on Nov 20, before any held-out run or evaluation labeling.

## v1 (2026-11-14)

**Prompts:** `PROMPT_FORWARD` and `PROMPT_BACKWARD` for diagnosis, `REPAIR_CODE_PROMPT` and
`REPAIR_FINAL_PROMPT` for repair, as first committed (`3da5b84`).

**What changed:** first version. Both diagnosis prompts use the labeling guide's rule and
categories and ask for JSON only; forward reads from step 0, backward traces the wrong final
value back. The code repair prompt asks for one code block that replaces step k in the same
Python session; the FINAL repair prompt asks for the answer in the required format, using only
printed values.

**Why:** a baseline set of prompts that match the human labels, so diagnoses can be scored
against them (RQ2) and fed straight to replay.

**Dev results (2026-11-15, Colab T4; `results/repair/qwen3-8b_20261106-0703/`):**
- 14B forward, diagnose → repair → replay, one attempt: **5/19 recovered** (4 by code repair:
  tasks 28, 252, 575, 649; 1 by FINAL repair: task 643). No abstentions, no context overflows,
  no prefix mismatches. **7.5k tokens per task** (diagnosis 2.1k, repair 1.9k, replay 3.6k).
- Diagnoser agreement: on **18/19 tasks at least 2 of the 3 diagnosers** (14B forward, 14B
  backward, 8B forward) name the same faulty step; 5 of those 18 were recovered. The majority
  differs from 14B forward on tasks 759, 587 and 588, none of which recovered.

**Findings (`scripts/inspect_repair.py`):**
- **Step 0 is diagnosed often.** 14B forward names step 0 on 9/19 tasks (14B backward 4/19, 8B
  forward 7/19). Whether that is right waits for the dev answer key (`labels/dev_key.csv`).
- **Task 759: a near-no-op repair from a false diagnosis.** The diagnosis claims TMAX and TMIN
  are stored in the `TMAX_F` column, which is not true. The repaired step 0 keeps the original
  filter and only adds a print of the observation types (the data has only TMAX). The worker
  then switched columns on its own.
- **Task 254: a repair that tries to solve the whole task.** The repaired step grew from 18 to
  34 lines and printed every final-answer value; the worker answered with no more code. The
  answer was still wrong.
- **The code-repair recoveries came from the worker.** On all four, the repaired step printed
  none of the final-answer values; the worker ran 1–5 more steps before answering correctly.
- **Quoted values in task 759's answer** (`@@median_tmax["58.64"]`): the scorer cannot read a
  quoted number, so an answer in this form is wrong whatever its values. Nothing in the
  pipeline catches this yet.
