# Labeling guide: earliest faulty step

Version 1.0 (frozen 2026-12-02 after the practice round; see Changes in v1.0). Don't change it while evaluation labeling is under way; record any later change in `CHANGES.md`.

These labels are the human ground truth for **RQ2** (how well each diagnoser localizes the faulty step) and give the failure category for **RQ3**. Both authors label the same failed traces **independently**. Cohen's kappa is computed on those independent labels; disagreements are settled afterwards.

## Which traces, and when

| Round | Traces | When |
|---|---|---|
| Practice | 5 failed **dev** traces from the pilot | Done: compared, agreed labels added to `labels/dev_key.csv`, guide frozen as v1.0. |
| Evaluation | ~50 failed **held-out** traces | After the diagnosis and repair prompts are frozen (Nov 20), so the labels cannot shape the prompts. |

The dev split has only 19 pilot failures, so the evaluation traces come from the held-out run: it has 50 failures (27.8% of 180), and all 50 are labeled.

## What you record

One row per trace in your own sheet (copy `docs/label_sheet_template.csv` to `labels/labels_<initials>.csv`):

| Column | Value |
|---|---|
| `task_id` | DABench question ID (the trace's `task_id`) |
| `labeler` | your initials |
| `faulty_step` | a step number (the `step` field in the trace), `FINAL`, or `NONE` |
| `category` | one of the seven categories below |
| `confidence` | `sure` or `unsure` |
| `ambiguous_reason` | required when `unsure`: why, and which other step competed |
| `notes` | one line: what is wrong, and what the fix would be |
| `minutes` | optional: time spent |

The labels match what `agentreplay/replay.py` can repair. A step number `k` means "rewrite step k's code and let the worker continue" (`replay(task, trace, k, repaired_code=...)`). `FINAL` means "only the final answer text is wrong" (`replay(..., repaired_answer=...)`). `NONE` means there is no step to repair (see `budget` and `benchmark_issue`).

## The rule

> The faulty step is the **earliest** step that is wrong given what the agent knew at that point, and that the run **never recovered from**.

A quick test: if this one step had been done correctly and the agent carried on normally, would it plausibly have reached the right answer? If yes, it is the faulty step. (With two independent mistakes no single fix passes this test; see Special cases.)

"Wrong" includes silent errors: a step that runs without an exception but computes the wrong thing.

## How to label one trace

1. Open it: `python -m scripts.show_trace <path to trace_<id>.json>`. It prints the question, constraints, required format, gold answer and every step.
2. Read the question, constraints and gold answer. Humans may look at the gold answer; models never do.
3. Work out what a correct solution would do. Open the CSV, or run a few lines yourself, if you need to.
4. Read the steps from step 0. For each one ask: is the code or decision right for this task? Is the output what you would expect? Does the next step use it correctly?
5. Stop at the first wrong step. Check that no later step noticed and fixed it; if one did, keep reading.
6. Pick the category, write one line of notes, and mark `unsure` if another step could also be the answer.

## Counts as faulty

- Misreading the question or ignoring a constraint (wrong subset, rounding not done as asked, wrong definition).
- Wrong column, rows, filter, grouping, join, data type, or missing-value handling.
- Wrong method: the wrong statistic, test, formula or parameter (for example sample vs. population standard deviation when the constraints say which).
- A code error the agent never recovered from, including one it kept repeating until it ran out of steps.
- A correct value written in the wrong format, key or precision in the final answer. Label `FINAL`.

## Does not count

- Harmless exploration: `df.head()`, `df.info()`, printing columns.
- Inefficiency, redundant steps, style.
- An error the agent notices and fixes later (a `NameError`, then a re-import that works).
- A step that is correct given its input but carries forward a wrong value from an earlier step. Label the earlier step.

## Special cases

| Situation | Label |
|---|---|
| Step k prints the right value, but a later step or the final answer uses it wrongly | The later step, or `FINAL` |
| Two independent mistakes | The earlier one; mark `unsure` and name the other step |
| A step with no code (the agent replied without a code block and was nudged) | Almost never the label. If its thought states a wrong plan that later steps follow, label the first step whose code carries out that plan |
| The run hit the 8-step limit with no final answer | The step where it went off track: the first step of an error loop it never escaped, or the step that chose an approach that could not work |
| The run hit the limit, but every step was correct and it only needed more steps | `NONE`, category `budget` |
| The code computed the right value, but the final answer rounds it wrongly | `FINAL`, category `format` |
| Code rounded too early, which changed later results | The step that rounded |
| Right values, but prose instead of `@key[value]`, or wrong keys | `FINAL`, category `format` |
| Right values and only the answer's format is wrong, even though a code step built that answer (e.g. it printed `@key` and the value with no brackets) | `FINAL`, category `format`, not that step (v1.0) |
| A multi-part answer with some parts wrong | The earliest step behind any wrong part |
| No sensible reading of the question gives the gold answer (the gold looks wrong, or the question can't be answered as asked) | `NONE`, category `benchmark_issue`, not a step, even if a step also looks wrong (v1.0); explain in notes |

Decide together, after labeling, whether `benchmark_issue` traces are excluded from RQ2 accuracy, and record the decision in `CHANGES.md`.

## Changes in v1.0

Agreed by both labelers after the practice round (5 dev traces):

1. **Format built by a code step.** If the values are right and only the answer's format is wrong, the label is `FINAL`, `format`, even when a code step built that answer (as in task 643).
2. **A gold answer no reading supports.** If no sensible reading of the question gives the gold answer, the label is `NONE`, `benchmark_issue`, instead of a step (as in task 252).

## Categories (RQ3)

One category per trace: the category of the faulty step.

| Category | Use when |
|---|---|
| `comprehension` | The agent misread the question or ignored a constraint |
| `data_handling` | Wrong column, rows, filter, grouping, data type or missing values |
| `method` | Wrong statistic, test, formula or parameter |
| `code_error` | An exception or bug the agent never fixed |
| `format` | Right values, wrong final-answer format, key or precision (label `FINAL`) |
| `budget` | All steps reasonable, but the run ran out of steps (label `NONE`) |
| `benchmark_issue` | No sensible reading of the question gives the gold answer (label `NONE`) |

The pilot's automatic `failure_type` (`wrong_value`, `bad_format`, `no_answer(max_steps)`) describes how a run ended. Your category describes why it failed, so the two often differ: a `bad_format` run can come from a `data_handling` mistake.

## Keeping the labels independent

Kappa only means something if neither labeler saw the other's answers.

- Label on your own. Don't discuss traces or open each other's sheet until both are finished.
- Keep your sheet out of the shared repo and Drive until both are finished.
- Never look at a model's diagnosis of a trace before labeling it.
- Don't run replay checks before your independent label is written; they belong to the adjudication step.
- Both label the same trace files.

## After both have finished

1. Run `python -m scripts.agreement labels/labels_KC.csv labels/labels_SR.csv`. It prints exact agreement and Cohen's kappa for `faulty_step` and for `category`, and writes `labels/disagreements.csv`.
2. Record those numbers. They are the inter-annotator agreement in the report; by the common Landis and Koch reading, 0.61–0.80 is substantial and above 0.80 almost perfect.
3. Go through each disagreement together and agree a final label in `labels/final.csv` (same columns, `labeler` = `final`). Replay checks are allowed here.
4. The final labels are the RQ2 ground truth. The independent labels are used only for kappa.

For `faulty_step`, kappa treats each label (step 0, step 1, ..., `FINAL`, `NONE`) as a category pooled across traces. Report exact agreement next to it, since the number of possible steps differs from trace to trace.

## Optional: checking a label with replay (adjudication only)

```python
import json
from agentreplay import data
from agentreplay.agent import OllamaLLM
from agentreplay.replay import replay
from agentreplay.scoring import score

qs = {q["id"]: q for q in data.load(data.download())}
trace = json.load(open("path/to/trace_447.json"))
task = qs[trace["task_id"]]
new = replay(task, trace, k=2, llm=OllamaLLM("qwen3:8b"), repaired_code="...your fix for step 2...")
print(score(new["final_answer"], task["gold"])[0])
```

For a `FINAL` label, use `replay(task, trace, k=None, repaired_answer="@key[value]")`.

A recovered run supports the label. A run that still fails is only weak evidence against it, because the worker can go wrong again after the fix.

## Worked examples (made up for illustration)

**A. Ignored constraint.** Question: mean temperature in Fahrenheit; constraint: convert Celsius to Fahrenheit. Step 0 loads the CSV (fine). Step 1 runs `m = df.temp_c.mean()` and prints `20.0`. Final answer `@mean_f[20.0]`.
Label: `1`, `comprehension`, `sure`. Notes: "ignores the C→F constraint; fix `df.temp_c.mean() * 9 / 5 + 32`".

**B. Unreadable answer.** Step 1 prints `39.20702541`. Final answer: "The mean age is 39.21."
Label: `FINAL`, `format`, `sure`. Notes: "right value, missing `@mean_age[...]`".

**C. Earlier error carried forward.** The constraint says to drop rows with a missing value in `BARO` only. Step 1 runs `df = df.dropna()` on every column. Step 2 computes the outlier count correctly on those rows. The final answer is wrong.
Label: `1`, `data_handling`, `sure`. Not step 2: it is correct for the data it was given.

**D. Stuck in a loop.** Step 2 fails with `KeyError: 'Date '` (the real column has no trailing space). Steps 3–7 retry the same key until the step limit.
Label: `2`, `code_error`, `sure`. Notes: "wrong column name; fix `df['Date']`".
