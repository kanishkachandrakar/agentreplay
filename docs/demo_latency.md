# Demo latency

## Demo dry run: Colab T4 through ngrok (2026-12-03)
A dry run of the demo as it will be given, through the Streamlit UI (`demo/app.py`) on the Mac. Ollama
**0.40.16** ran on a **Colab T4** (`notebooks/demo_server.ipynb`), with the frozen models `qwen3:14b`
(ID `bdbd181c33f2`) and `qwen3:8b` (ID `500a1f067a9f`), reached through an **ngrok** tunnel. Times
and costs are the ones the UI reported, except where noted.

| Task | Mode | Result | Time | Tokens | LLM calls | Tool calls |
|---|---|---|---|---|---|---|
| 575 | full | recovered, code repair | 132.7 s | 14,834 | 6 | 5 |
| 643 | fast | recovered, format fix | 54 s (stopwatch) | 5,347 | 4 | — |
| 759 | full | **not recovered**: the repair kept `obs_value`; replayed 14.8 / 69.9 | 246.7 s | 20,019 | 11 | — |

| Warm-up (one throwaway prompt) | qwen3:14b | qwen3:8b |
|---|---|---|
| first load on a fresh runtime | 182 s | 80 s |
| later warm-ups | 39 s | 24 s |

- **The T4 is about 3× faster than the laptop:** 575 in full mode took 132.7 s here, against 404–471 s
  on the M3 below.
- **643's time is from a stopwatch.** In fast mode the UI showed "seconds n/a" because the saved
  diagnoses have no time. It now shows the live repair and replay seconds.
- **The token and LLM-call counts in fast mode include the saved diagnoses** (from the frozen dev run),
  not only the live repair.
- **759 is not recovered on 0.40.16.** It was recovered in the dev oracle cap-1 run, which used Ollama
  0.40.19 (see `CHANGES.md` and `docs/prompt_log.md`). The demo leads with 575, then 643.
- **Warm up well before the slot.** The first load of each model on a fresh runtime takes minutes.

## Laptop: Apple M3 (2026-11-25)

Measured 2026-11-25 with `scripts/demo_latency.py --warmup` on an **Apple M3, 16 GB** (unified
memory), **Ollama 0.40.18**, frozen models `qwen3:14b` (ID `bdbd181c33f2`) and `qwen3:8b`
(ID `500a1f067a9f`). One task per run, the full loop at attempt cap 1, oracle mode: three
diagnoses, a vote (a local 2-of-3 vote for timing, since `voting.vote()` is still a stub),
the repair, the replay, and the check. Models are swapped as on the T4 (14B → 8B → 14B → 8B), and each
is loaded, then sent one throwaway prompt (warmup), before its phase is timed. The raw output
of these runs is not committed. To reproduce, run:

```
.venv/bin/python -m scripts.demo_latency <task> --warmup --traces_dir <dev pilot traces>
```

### Summary

| Run | Path | Total | Pipeline (no loads) | Loads + warmups | Recovered |
|---|---|---|---|---|---|
| 575, run 1 | code repair of step 3 | 471 s (7.9 min) | 435 s | 37 s | yes |
| 575, run 2 | code repair of step 3 | 404 s (6.7 min) | 367 s | 37 s | yes |
| 656 | code repair of step 1 | 417 s (6.9 min) | 377 s | 39 s | yes |
| 643 | FINAL (format) repair, no replay model call | 220 s (3.7 min) | 187 s | 33 s | yes |

**Claims these numbers support:**
- One task through the whole loop takes about 7 minutes on this laptop, or about 3.5 minutes
  for a format-only fix.
- Model loading costs about 35–40 s per task.
- Peak memory is 10.4 GB (Ollama processes' summed RSS, and the largest allocation `/api/ps`
  reported: `qwen3:14b` at 16k context, all on the GPU).
- The same repair on the same task varies by about 15% in wall-clock time between runs
  (575: 471 s vs 404 s), with identical outputs.

### Per-phase wall-clock time (seconds)

| Phase | 575 run 1 | 575 run 2 | 656 | 643 |
|---|---|---|---|---|
| load qwen3:14b (num_ctx 16384) | 12.2 | 12.6 | 13.5 | 13.9 |
| diagnose 1: 14B forward | 107.8 | 97.4 | 84.1 | 78.8 |
| diagnose 2: 14B backward | 32.6 | 36.9 | 42.3 | 30.0 |
| load qwen3:8b (num_ctx 16384, diagnoser) | 4.2 | 4.1 | 4.5 | 3.9 |
| diagnose 3: 8B forward | 52.5 | 43.5 | 46.1 | 27.9 |
| vote | 0.0 | 0.0 | 0.0 | 0.0 |
| load qwen3:14b again | 9.9 | 10.9 | 12.1 | 10.9 |
| repair: 14B | 150.1 | 108.4 | 109.8 | 50.3 |
| load qwen3:8b (num_ctx 8192, worker) | 5.4 | 4.9 | 4.1 | — |
| replay: 8B | 91.7 (2 calls) | 80.5 (2 calls) | 94.9 (3 calls) | 0.0 (answer only) |
| check | 0.0 | 0.0 | 0.0 | 0.0 |
| warmups (4, or 3 for 643; not part of the pipeline) | 4.3 | 3.8 | 4.4 | 3.4 |
| **total** | **471.4** | **403.6** | **416.7** | **219.5** |

Unloads take 0.0–0.3 s each and are included in the totals.

### Where the time goes

Ollama's own timings split each call into prompt evaluation and generation:

| Call (575 run 2) | Prompt tokens | Prompt eval | Generated tokens | Generation |
|---|---|---|---|---|
| diagnose 1: 14B forward | 2,538 | 78.1 s | 43 | 19.2 s |
| diagnose 2: 14B backward | 2,574 | 20.5 s | 40 | 16.3 s |
| diagnose 3: 8B forward | 2,538 | 36.1 s | 37 | 7.4 s |
| repair: 14B | 2,213 | 68.3 s | 113 | 40.0 s |
| replay: 8B (2 calls) | 3,556 | 26.1 s | 268 | 52.9 s |

- **Most of the time is prompt evaluation of long trace prompts, not warm-up.** Warmup did not
  remove the slow first diagnosis: on 575 it took 97–108 s with warmup and 100 s without it in an
  earlier run. The second 14B diagnosis is 3–4× faster because it shares most of its prompt with the
  first, and Ollama reuses the cached prefix. The repair has a different system prompt, so it
  pays the full prompt evaluation again.
- **Generation is slow on this machine:** about 2–3 tokens/s for the 14B model and 5 tokens/s
  for the 8B model. After the runs, the Mac had 13.8 GB of 14.3 GB swap in use and 9% of memory
  free, with other applications open. Memory pressure is a likely contributor, but it was not
  isolated. Closing other applications before the demo should help; this is untested.

### Same results as the Colab evaluation?

The script compares each run with the Colab v3 run (Ollama 0.40.16, T4,
`results/repair/qwen3-8b_20261106-0703/qwen3-14b_forward_v3`):

| Task | 14B forward diagnosis | Route | Repair (code or answer) | Final answer | Recovered |
|---|---|---|---|---|---|
| 575 (both runs) | same | same | same | same | same (yes) |
| 656 | same | same | **different code** (same intent: find the X column) | same | same (yes) |
| 643 | **different** (NONE here, FINAL on Colab) | same (format check) | same | same | same (yes) |

On 643, the format check routes the run to the FINAL repair whatever the diagnosis says, so the
different diagnosis has no effect. The 2-of-3 vote also named FINAL. On 656, the teacher at
temperature 0 wrote different code on the two machines, but the replay reached the same answer.
Outputs at temperature 0 are therefore not guaranteed to be identical across Ollama versions
or hardware, so the demo should not claim they are.
