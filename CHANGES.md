# Changes from the proposal

| Date | Change | Reason |
|---|---|---|
| 2026-11-06 | Using the public DABench dev set: 257 questions over 52 CSVs (not 603 / 124). Split by CSV: 77 dev, 180 held-out. | The DABench test set is not public. |
| 2026-11-06 | Pilot and model freeze moved from Nov 4 to ~Nov 9. | Repo setup took longer than planned. |
| 2026-11-06 | Pilot completed and worker model frozen on Nov 6 (planned Nov 4, then ~Nov 9). | Pilot failure rate (38%) was within the 25-60% target, so no model change was needed. |
| 2026-11-06 | Added replay (agentreplay/replay.py) and tests; capped error messages at 1,000 chars; pinned pandas<3 to match Colab. | Replay must reproduce recorded steps exactly; one pilot error message was 12,000 chars. |

| 2026-11-11 | Baselines retry with Qwen3 non-thinking sampling (temperature 0.7, top_p 0.8, top_k 20, min_p 0), seed = attempt number; same frozen qwen3:8b (ID checked at start). | At temperature 0 a restart reproduces the failed run exactly. |
| 2026-11-11 | Error-only baseline: a fresh run whose prompt adds the failed run's final answer (or "used all 8 steps") and its last step's error; no steps, gold or per-answer scores. Run by the 8B worker. | 10 of 19 pilot failures are wrong values with no error message. |
| 2026-11-12 | Baselines run on the 19 failed dev runs: restart x5, error-only x3, on a Colab T4. | Tuning on dev only; held-out runs wait for evaluation. |
| 2026-11-14 | Diagnoser and repair (agentreplay/diagnose.py, scripts/run_repair.py): a teacher (default qwen3:14b, num_ctx 16384) names the faulty step with a forward or backward prompt using the labeling guide's labels, rewrites that step (or the final answer for FINAL; NONE abstains), and the frozen qwen3:8b replays it at temperature 0. One attempt per task; an unusable reply is retried once, then abstains. Runs model-major (all diagnoses, then all repairs, then all replays). `check_model` can now look up an ID without checking it. | Single-attempt numbers comparable to the baselines; one model loaded at a time on a T4; three diagnoser outputs (14B forward, 14B backward, 8B forward) for voting. The teacher sees no gold answers, only "marked incorrect". |
| 2026-11-15 | Diagnose → repair → replay run on the 19 failed dev runs: teacher qwen3:14b (ID bdbd181c33f2, num_ctx 16384) with the forward prompt, one attempt per task, on a Colab T4 (Ollama 0.40.16). Diagnose-only runs of qwen3:14b backward and qwen3:8b forward on the same traces, for voting. | Tuning on dev only; held-out runs wait for evaluation. |
