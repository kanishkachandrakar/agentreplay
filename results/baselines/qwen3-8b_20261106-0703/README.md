# Baselines on the failed dev runs (RQ1)

Inputs: the 19 dev tasks the frozen worker failed in the pilot (`results/pilot/qwen3-8b_20261106-0703`). restart and error_only ran on 2026-11-12; teacher_restart and the format check ran on 2026-11-17. All runs were on a Colab T4 with Ollama 0.40.16, run by Shreya Rathi.

## Setup

- **Models:** worker `qwen3:8b` (ID `500a1f067a9f`) and teacher `qwen3:14b` (ID `bdbd181c33f2`). Each run checks the model ID before it starts.
- **Retry sampling:** temperature 0.7, top_p 0.8, top_k 20, min_p 0 (Qwen3 non-thinking settings), with seed = attempt number. The pilot ran at temperature 0, so an unchanged restart would repeat the failed run exactly.
- **Same harness as the pilot:** at most 8 steps, 60 s per code step, a fresh executor for every attempt.
- **restart:** the worker, the task prompt only. 5 attempts per task.
- **error_only:** the worker, the task prompt plus how the failed pilot run ended: its final answer (or "used all 8 steps") and its last step's error. No steps, gold answers or per-answer scores. 3 attempts per task.
- **teacher_restart:** the teacher in the worker's place, the task prompt only, with the same harness and sampling as restart. 3 attempts per task. It separates the effect of the trace from the effect of a stronger model.
- **Format check:** every failed attempt goes through `format_fix` (prompts v3), as in the repair method. If an answer breaks the required format but every value in it was printed, the teacher rewrites the answer line (the FINAL repair, temperature 0, num_ctx 16384), and the rewritten answer is scored. The teacher's tokens are added to that attempt's cost. Correct attempts are left as they are.
- **Code:** `agentreplay/baselines.py`, `scripts/run_baselines.py`, `scripts/format_check_baselines.py`, `notebooks/baselines.ipynb`, `notebooks/heldout_and_teacher.ipynb`.

## Results (19 failed tasks), without → with the format check

| | restart | error_only | teacher_restart |
|---|---|---|---|
| Attempts per task | 5 | 3 | 3 |
| Fixed on attempt 1 | 3/19 → 6/19 | 4/19 → 8/19 | 7/19 → 9/19 |
| Average single attempt | 18.9% → 36.8% | 17.5% → 40.4% | 36.8% → 45.6% |
| Fixed within 3 attempts | 6/19 → 10/19 | 6/19 → 11/19 | 10/19 → 11/19 |
| Fixed within 5 attempts | 9/19 → 12/19 | not run | not run |
| Tokens per attempt | 6,168 → 6,459 | 7,707 → 8,044 | 5,731 → 5,842 |
| LLM calls per attempt | 5.4 → 5.6 | 5.8 → 6.1 | 5.3 → 5.4 |
| Seconds per attempt (T4, without the check) | 31.1 | 38.9 | 46.9 |
| Attempts that hit the 8-step limit | 19/95 | 17/57 | 8/57 |

What the format check did:

| | restart | error_only | teacher_restart |
|---|---|---|---|
| Failed attempts checked | 77 | 47 | 36 |
| Format-only, sent to the FINAL repair | 20 | 14 | 5 |
| Fixed by the FINAL repair | 17 | 13 | 5 |
| Teacher tokens, all attempts | 27,629 | 19,175 | 6,308 |

## What it shows

- **The format check matters for every baseline.** It doubles the one-attempt recovery of restart (3 → 6) and of error_only (4 → 8), for about 300 extra tokens per attempt. Without the check, the baselines look much weaker than they are.
- **With the check, at one attempt:** teacher_restart fixes 9/19 (about 5.8k tokens per attempt), error_only 8/19 (8.0k), and restart 6/19 (6.5k). The repair method (prompts v3, 14B forward) also fixes 9/19 in one attempt, at about 7.6k tokens per task (see the main README).
- **On dev, the repair method does not beat the teacher restarting from scratch.** The trace's benefit is not visible yet. The repair prompts were also tuned on these 19 tasks, so the held-out evaluation is the real test.
- **teacher_restart gains least from the check** (7 → 9). The 14B model makes fewer format-only mistakes: 5 of its 36 failed attempts, against 20 of 77 for restart.
- **With the check, error_only is slightly ahead of restart** (8 vs. 6 on attempt 1, 11 vs. 10 within 3). Without the check they were level.
- **The sample is small.** With 19 tasks, one task moves a rate by 5.3 points, so ties and 1–2 task gaps are within noise.

## Files

- `restart.jsonl`, `error_only.jsonl`, `teacher_restart.jsonl`: one row per attempt with the task, seed, result, failure type, tokens, calls, seconds and model ID.
- `<method>_summary.json`: recovery rates and mean cost per attempt, without the check.
- `<method>_format_check.jsonl`: one row per failed attempt with the route, reason, repaired answer, result and teacher tokens.
- `format_check_summary.json`: every baseline without and with the check.
- Per-attempt traces (`<method>/trace_<id>_a<n>.json`) are git-ignored. They are kept in Drive under `agentreplay-baselines/qwen3-8b_20261106-0703/`.

## Notes

- `error_only.jsonl` also has 2 rows for task 759 attempt 1 marked `harness_error`. They come from a Colab session that had no GPU, where calls timed out. The attempt was rerun on the T4, and the summaries count only the finished row.
- Seconds per attempt do not include the teacher's time for the format check.
- Timestamps in the rows are UTC (Colab's clock).

## Reproduce

```
python -m scripts.run_baselines --method restart --attempts 5
python -m scripts.run_baselines --method error_only --attempts 3 --traces_dir <folder with the pilot's trace_<id>.json files>
python -m scripts.run_baselines --method teacher_restart --attempts 3
python -m scripts.format_check_baselines --dir <folder with the rows and the <method>/ trace folders>
```

Rerunning any command resumes: finished attempts and checks are skipped.
