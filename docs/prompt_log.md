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
- **Task 252's recovery is an artifact, so genuine code recoveries are 3/19** (28, 575, 649;
  4/19 counting the FINAL fix). The repaired step computes skewness over the whole 1992 column,
  which gives one number; `argmax()` of a single number is 0, so the worker reports row 0,
  Afghanistan, which happens to match the gold answer. The scorer marks it correct.
- Diagnoser agreement: on **18/19 tasks at least 2 of the 3 diagnosers** (14B forward, 14B
  backward, 8B forward) name the same faulty step; 5 of those 18 were recovered. The majority
  differs from 14B forward on tasks 759, 587 and 588, none of which recovered.

**Against the dev key** (`labels/dev_key.csv`: 14 of the 19 tasks labeled, Claude draft checked
by KC; `scripts/localization.py`):

| Diagnoser | faulty_step | category | FINAL labels found | step-0 calls right |
|---|---|---|---|---|
| 14B forward | 7/14 | 6/14 | 0/4 | 2/6 |
| 14B backward | 9/14 | 6/14 | 2/4 | 1/3 |
| 8B forward | 5/14 | 4/14 | 0/4 | 2/6 |
| Majority (2 of 3) | 7/14 | 5/14 | 0/4 | 2/6 |

- **Format-only failures are the biggest miss.** 4 of 14B forward's 7 misses (tasks 447, 214,
  451, 254) are labeled FINAL, and it called each a code step. 14B backward finds 2 of the 4.
- Majority voting is no better than 14B forward alone on this key.

**Findings (`scripts/inspect_repair.py`):**
- **Step 0 is diagnosed often.** 14B forward names step 0 on 9/19 tasks (14B backward 4/19, 8B
  forward 7/19). Against the dev key, 14B forward's step-0 calls are right on 2 of the 6
  labeled tasks where it made one.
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
