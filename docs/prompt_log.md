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

## v2 (2026-11-15)

**Prompts:** `PROMPT_VERSION = "v2"` in `agentreplay/diagnose.py`, recorded in every row. Runs
write to `*_v2` folders; v1 results stay where they are.

**What changed:**
- Diagnosis (forward and backward), two new rules: "If the printed outputs already contain the
  values the question asks for and only the final answer line is malformed, label FINAL." and
  "A data-loading or inspection step is the faulty step only if what it loaded or how it parsed
  the data is itself wrong and later steps depend on it."
- Code repair: fix only step k and don't compute later steps' results; change the computation
  the diagnosis names; base claims on printed outputs, and check-and-print anything the trace
  doesn't show before relying on it.
- FINAL repair: every @name once, value in square brackets, no quotes.
- Deterministic checks (`agentreplay/checks.py`, no LLM, no gold):
  - **No-op guard:** a repair equal to the original step once comments, blank lines and print()
    calls are removed is retried once with feedback, then abstains (`repair_noop`).
  - **Whole-task flag** (analysis only): the repaired step printed every answer value and the
    worker answered without more code.
  - **Answer-format check:** names from the task's format string, each once, bracketed,
    unquoted (a doubled @ is fine). A failed run whose answer fails it gets the FINAL repair
    instead of the diagnosed step; a code repair whose replayed answer fails it gets one FINAL
    repair after replay. Both count in the FINAL/format bucket. `--no_format_check` is the
    ablation.

**Why:** v1's findings: format-only failures diagnosed as code steps (4 of 14B forward's 7
misses), step 0 over-diagnosed, a near-no-op repair (759), a whole-task repair (254), and 759's
replayed answer quoted (its values were right; only the quotes failed).

**Expected effect of the format check** (run offline on the v1 traces, no model calls):
- Before repair it fires on 7 of the 19 failed runs: 447, 214, 451 and 254 (all labeled FINAL
  in the dev key), 643 (v1's FINAL recovery), and 28 and 760, whose key labels are code steps
  (6 and 0). Those two now get an answer-line fix instead of a code repair; 28 was a v1 code
  recovery, so v2 may lose it.
- After replay it would have fired on 759 (quoted values) among the tasks it doesn't already
  route before repair.
- Known cost: quoted values always fail, but tasks 550 and 760 have quoted gold answers, so the
  check can turn a right quoted answer on those into a wrong unquoted one.

**Dev results (2026-11-15, Colab T4; `results/repair/qwen3-8b_20261106-0703/*_v2/`):**

| 14B forward | v1 | v2 |
|---|---|---|
| Code-repair recoveries (scorer) | 4/19: 28, 252, 575, 649 | 4/19: 575, 590, 649, 656 |
| ... caused by the repair | 2/19: 28, 575 (252 artifact, 649 incidental) | 3/19: 575, 590, 656 (649 incidental) |
| Format (FINAL) recoveries | 1/19: 643 | 3/19: 214, 447, 643 (all via the format check before repair) |
| Abstentions | 0 | 1 (759, no-op twice) |
| No-op repairs caught | n/a | 2 (419 fixed on retry, 759 abstained) |
| Whole-task repairs | 254 (by inspection) | 0 |
| Format fixes after replay | n/a | 0 needed |
| Tokens per task | 7.5k | 7.2k (diagnosis 2.1k, repair 2.1k, replay 3.0k) |

Against the dev key (14 tasks):

| Diagnoser | faulty_step v1 → v2 | category v1 → v2 | FINAL labels found v1 → v2 |
|---|---|---|---|
| 14B forward | 7 → 8 | 6 → 8 | 0 → 1 |
| 14B backward | 9 → **10** | 6 → 7 | 2 → **3** |
| 8B forward | 5 → 6 | 4 → 5 | 0 → 0 |
| Majority (2 of 3) | 7 → 8 | 5 → 6 | 0 → 1 |

**Findings:**
- **14B backward alone (10/14) beats the 2-of-3 majority (8/14)** on faulty_step and finds 3 of
  the 4 FINAL labels; the majority finds 1.
- **Routing problem: the format check sends 28 and 760 away from their code steps.** Both have
  malformed answers, but the dev key labels them code steps (6 and 0): 28's answer leaves out
  names whose values were never computed, and 760's answer is the template's placeholder
  (`station`). The FINAL repair can only reuse printed values, so both failed; 28 was a v1 code
  recovery.
- **451: right values, lost on spacing.** The FINAL repair wrote `{'DATE TIME':0, ...}`; the gold
  has a space after each colon, and the scorer compares strings exactly.
- **254: right countries, quoted again.** The FINAL repair wrote `["Kuwait", "Saudi Arabia"]`
  even after the retry named the quotes; the answer was kept with `format_ok: False`.
- **759: the no-op guard abstained.** The teacher returned the original step with only comments
  and prints changed, twice, so nothing was replayed (v1 replayed that near-copy).
- **Artifact check (`scripts/inspect_repair.py --version v2`):** 575 (`pearsonr`, then the worker
  drops NaN rows), 590 (correct column names; the worker finds the target is constant, so the
  prediction is 4) and 656 (finds the `X` column; z-scores, mean, std) are genuine. 649 is
  incidental in both v1 and v2: the original run had already recovered from the step-0
  `KeyError`, and its real mistake was a hand-written population std at step 2; after the
  step-0 repair the worker happened to use pandas' sample `.std()`, which matches the gold.
- 590's repaired step dropped the original's `datetime` import and raised a `NameError`, which
  the worker fixed in the next step.

## v3 (2026-11-15, last tuning round before the Nov 20 freeze)

**Prompts:** `PROMPT_VERSION = "v3"`; runs write to `*_v3` folders. Diagnosis prompts and the
code repair prompt are unchanged from v2.

**What changed:**
- **Routing before repair** (`checks.format_only_failure`, deterministic, no gold): a malformed
  answer goes to the FINAL repair only if it holds a value for every @name in the task's format
  and every value appears in the run's printed outputs. Otherwise the diagnosed step is
  repaired, and the format check still runs after replay.
- **FINAL repair prompt:** copy each value exactly as printed (same spacing and punctuation;
  round only if the constraints ask for fewer decimals), never wrap a value in quotation marks,
  and write a list of strings as items separated by a comma and a space.

**Why:** v2 sent 28 and 760 to the FINAL repair although their answers held values that were
never computed or printed, and lost both; 451 failed on the spacing inside a dict and 254 on
quotes around the countries.

**Expected routing** (run offline on the pilot traces, no model calls): the format-only rule
sends 447, 214, 451, 254 and 643 to the FINAL repair and 28 and 760 to their diagnosed steps.
That matches the dev key on all six labeled tasks. 760 goes to code because the count it gives
(0) was never printed, not because of its placeholder: `station` is printed as a column name.

**Dev results (2026-11-15, Colab T4, Ollama 0.40.16; `results/repair/qwen3-8b_20261106-0703/*_v3/`):**
All rows have prompt_version v3, teacher ID bdbd181c33f2, worker ID 500a1f067a9f, and no harness
errors. The summaries match values recomputed from the rows.

| 14B forward | v1 | v2 | v3 |
|---|---|---|---|
| Recovered (single attempt) | 5/19 | 7/19 | **9/19** |
| Code-repair recoveries (scorer) | 4: 28, 252, 575, 649 | 4: 575, 590, 649, 656 | 4: 575, 590, 649, 656 |
| ... caused by the repair | 2: 28, 575 | 3: 575, 590, 656 | 3: 575, 590, 656 |
| Format (FINAL) recoveries | 1: 643 | 3: 214, 447, 643 | **5: 214, 254, 447, 451, 643** |
| Routed by the format check / by the diagnosis | – / 19 | 7 / 12 | 5 / 14 |
| Format fixes after replay | n/a | 0 | 1 (760, not recovered) |
| Abstentions | 0 | 1 (759) | 1 (759) |
| No-op repairs caught | n/a | 2 (419, 759) | 2 (419, 759) |
| Whole-task repairs | 254 (by inspection) | 0 | 0 |
| Tokens per task | 7.5k | 7.2k | 7.6k (diagnosis 2.1k, repair 2.1k, replay 3.3k, format fix 0.1k) |
| LLM calls per task | 4.68 | 4.26 | 4.47 |

**Localization:** the diagnosis prompts did not change, and at temperature 0 all three v3
diagnosers return the same diagnoses as v2 on all 19 tasks, so the dev-key scores are v2's: 14B
forward 8/14, 14B backward 10/14, 8B forward 6/14, majority 8/14 (FINAL labels found 1, 3, 0, 1
of 4).

| Task | v2 route → result | v3 route → result |
|---|---|---|
| 28 | format check → FINAL, wrong | diagnosis (step 1) → code, wrong |
| 254 | format check → FINAL, wrong (quoted) | format check → FINAL, **right** (`@outlier_countries[Kuwait, Saudi Arabia]`) |
| 451 | format check → FINAL, wrong (`'DATE TIME':0`) | format check → FINAL, **right** (`'DATE TIME': 0`) |
| 760 | format check → FINAL, wrong (`station`) | diagnosis (step 2) → code, then format fix after replay, wrong |
| other 15 | same repair and same answer in v2 and v3 | |

**Findings:**
- **All of v3's gain is in format fixes.** 254 and 451 now recover because the FINAL prompt
  copies values as printed and drops quotes. These are the tasks the change was written for, so
  the dev gain overstates what to expect on held-out.
- **Routing now matches the dev key on all six labeled tasks with malformed answers, but neither rerouted
  task recovered.** 28: the repaired step 1 only added a dtype print (the diagnosis said `region`
  was normalized; it wasn't). The worker then hit a `TypeError` on `region`, answered
  `@mean_region[southeast]` and `@mean_charges[0.461]` (mean_age's value; charges was never
  printed). 760: the repaired step 2 showed that no station has a missing `obs_value`; the worker
  answered `["None"]`, and the format fix after replay removed the quotes. The answer was still
  wrong.
- **Code repairs are unchanged:** on the 12 tasks routed by diagnosis in both versions, the v3
  repairs and replayed answers are identical to v2's.
- **Artifact check (`scripts/inspect_repair.py --version v3 --task 575 590 649 656`):** the same
  repairs and worker steps as v2. 575 (`pearsonr` → `nan`; the worker drops NaN rows, r 0.91),
  590 (correct column names; the target is constant, so 4) and 656 (finds `X`; z-scores, mean,
  std) are genuine computations. 649 is incidental: the original run's real mistake was a
  population std at step 2, and after the step-0 repair the worker happened to use pandas'
  sample `.std()`.

**Error-analysis flags:** 649 recovered incidentally (worker switched to sample std after an
unrelated step-0 fix); 590 target column is constant.

**Freeze decision** (rule in `CHANGES.md`): v3 has the highest single-attempt recovery (9/19 vs
7/19 for v2 and 5/19 for v1), so v3 is the version to freeze. The tie-breakers were not needed;
majority localization is 8/14 for both v2 and v3.

## Repair loop with voting, dev oracle cap 1 (2026-12-01, prompts v3 frozen)
Run: `results/graph/dev_oracle_cap1` (CHANGES.md, 2026-12-01). 10/19 recovered: 4 by code repair
(575, 590, 649, 656) and 6 by format fixes (214, 254, 447, 451, 643, 759). 28 and 588 abstained at
the vote. The only task v3's 14B forward run did not recover is 759.

- **759 is a genuine recovery, checked by hand.** The vote (0, 1, 1) picked step 1 over 14B
  forward's step 0. The step-1 repair computes the median and range of `TMAX_F` for each of
  `obs_type == "TMAX"` and `"TMIN"`, which is what the question asks for (TMAX_F per observation
  type). The replayed answer had the right values in quotes (`@@median_tmax["58.64"]`), so the
  format fix removed the quotes and the doubled `@`. The gold has only `median_tmax` 58.64 and
  `range_tmax` 125.82, and both are right after the step-1 repair. `median_tmin` and `range_tmin`
  come out `nan` because the data has no TMIN rows, and the scorer does not score them.
  759 counts as a format fix because the answer needed one, but the values come from the code repair.
- **759's recovery does not reproduce on Ollama 0.40.16** (demo dry run, 2026-12-03: Colab T4 through
  ngrok, full mode, the frozen models). The repair kept `obs_value`, the replayed answer still had
  14.8 / 69.9, and the task was not recovered. Temperature-0 outputs can differ across Ollama
  versions. The dev oracle cap-1 run used 0.40.19 (it ran before the version pin), while the held-out
  runs and the demo use 0.40.16. So the dev cap-1 numbers above are 0.40.19 numbers, and 759 is not a
  stable example of what voting adds.
