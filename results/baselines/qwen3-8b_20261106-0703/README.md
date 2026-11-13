# Baselines on the failed dev runs (RQ1)

Run on 2026-11-12 on a Colab T4 by Shreya Rathi. Inputs: the 19 dev tasks the frozen worker failed in the pilot (`results/pilot/qwen3-8b_20261106-0703`).

## Setup

- **Worker:** `qwen3:8b`, ID `500a1f067a9f`, Ollama 0.40.16. This is the frozen pilot model, and the script checks the ID before running.
- **Retry sampling:** temperature 0.7, top_p 0.8, top_k 20, min_p 0 (Qwen3 non-thinking settings), with seed = attempt number. The pilot ran at temperature 0, so an unchanged restart would repeat the failed run exactly.
- **Same harness as the pilot:** at most 8 steps, 60 s per code step, a fresh executor for every attempt.
- **restart:** the task prompt only. 5 attempts per task.
- **error_only:** the task prompt plus how the failed pilot run ended: its final answer (or "used all 8 steps") and its last step's error. No steps, gold answers or per-answer scores. 3 attempts per task.
- **Code:** `agentreplay/baselines.py`, `scripts/run_baselines.py`, `notebooks/baselines.ipynb`.

## Results (19 failed tasks)

| | restart (5 attempts) | error_only (3 attempts) |
|---|---|---|
| Fixed on attempt 1 | 3/19 (15.8%) | 4/19 (21.1%) |
| Average single attempt | 18/95 (18.9%) | 10/57 (17.5%) |
| Fixed within 3 attempts | 6/19 (31.6%) | 6/19 (31.6%) |
| Fixed within 5 attempts | 9/19 (47.4%) | not run |
| Tokens per attempt | 6,168 | 7,707 |
| LLM calls per attempt | 5.4 | 5.8 |
| Tool calls per attempt | 4.6 | 5.1 |
| Seconds per attempt (T4) | 31.1 | 38.9 |
| Attempts that hit the 8-step limit | 19/95 (20%) | 17/57 (30%) |

Tasks fixed by any attempt:
- restart: 28, 214, 452, 453, 575, 587, 643, 656, 759.
- error_only: 28, 452, 453, 575, 590, 760. Tasks 590 and 760 were fixed only by error_only.

## What it shows

- **The final-error hint does not beat plain resampling.** At 3 attempts both fix 6 of 19 tasks, and error_only uses about 25% more tokens per attempt.
- **Restart is ahead at equal tokens.** 3 error_only attempts (about 23.1k tokens) fix 6/19; 4 restarts (about 24.7k tokens) fix 8/19.
- **The bar for the repair method:** at roughly 18–25k tokens, restart already fixes 32–42% of these failures.
- **error_only runs hit the step limit more often** (30% vs. 20% of attempts). The note about the failed run may push the model into longer attempts.
- **The sample is small.** With 19 tasks, one task moves a rate by 5.3 points, so treat these as rough.

## Files

- `restart.jsonl`, `error_only.jsonl`: one row per attempt with the task, seed, result, failure type, tokens, calls, seconds and model ID.
- `restart_summary.json`, `error_only_summary.json`: recovery rates and mean cost per attempt.
- Per-attempt traces (`restart/trace_<id>_a<n>.json`, `error_only/...`) are git-ignored. They are in the team's shared Drive folder under `results/baselines/qwen3-8b_20261106-0703/`.

## Notes

- `error_only.jsonl` also has 2 rows for task 759 attempt 1 marked `harness_error`. They come from a Colab session that had no GPU, where calls timed out. The attempt was rerun on the T4, and the summaries count only the finished row.
- Timestamps in the rows are UTC (Colab's clock).

## Reproduce

```
python -m scripts.run_baselines --method restart --attempts 5
python -m scripts.run_baselines --method error_only --attempts 3 --traces_dir <folder with the pilot's trace_<id>.json files>
```

Rerunning the same command resumes: finished attempts are skipped.
