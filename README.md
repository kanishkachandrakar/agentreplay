# AgentReplay

Execution-grounded diagnosis and repair of failed LLM agent runs.
NYU CSCI-GA 3033-091 final project — Kanishka Chandrakar & Shreya Rathi.

A small open-weight worker agent answers data-analysis questions from
[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent) by writing Python step by step.
Each step is logged as a structured trace. When a run fails, AgentReplay localizes the faulty
step, repairs it, replays the run in a clean environment, and checks the answer.

## Who this is for
Developers debugging data-analysis agents built on small open-weight models that run locally:
teams that can't use paid APIs, whose data shouldn't leave the machine, or who have one
consumer GPU. Everything here runs on Ollama with no API keys.

## Hypotheses and assumptions
- **H1:** Repairing the faulty step and replaying from there recovers more failed runs than
  restarting or retrying with the error message, at the same token budget.
- **H2:** Voting among several diagnosers finds the faulty step more accurately than a single
  diagnoser.
- **H3:** How often a failure can be recovered depends on its type (for example, a misread
  question versus a code error versus a formatting slip).

We assume:
- **An oracle tells us which runs failed.** Repair starts only on runs the DABench scorer marked
  wrong. In real use that signal would come from a test, a user, or a reviewer.
- **Recorded steps replay the same way.** Re-running the steps before the repair gives the same
  outputs as the original run. Replay checks this and records any step that differs.

## Scope
- **Data:** the public InfiAgent-DABench dev set: 257 questions over 52 CSV files. Prompts are
  tuned on 77 dev questions; 180 questions are held out for evaluation.
- **Models:** `qwen3:8b` as the worker, `qwen3:14b` as the teacher, via Ollama.
- **Hardware:** a single Colab T4 GPU.
- **What the results cover:** closed-form data-analysis questions answered by writing Python, with
  these models and this step budget (8 steps).
- **What they don't cover:** other agent types (web, tool use, multi-agent apps), larger or
  closed models, open-ended answers without an exact scorer, or failures that no oracle flags.

## Status
- [x] Data loader with CSV-grouped dev/held-out split (77 / 180 questions)
- [x] Worker agent, sandboxed executor, trace logger, official-rule scoring
- [x] Pilot run and model freeze
- [x] Baselines: restart, error-only repair, teacher-restart; format check on baseline outputs
- [x] Diagnoser (forward / backward prompt) → repair → replay, single attempt
- [x] Held-out worker run (180 questions)
- [x] LangGraph loop: diagnose (3-agent voting) → repair → replay → check
- [x] Held-out evaluation of the loop (oracle cap 1 and 3, harm mode)
- [x] Held-out baselines (restart, error-only, teacher-restart; each with the format check)
- [x] Human labels of the 50 held-out failures, adjudicated into `labels/final.csv`
- [x] Analysis: RQ1 to RQ3, ablations (format check off, oracle step), error analysis
- [x] Demo UI (Streamlit), dry run on a Colab T4

How we address the TA's proposal feedback: [docs/ta_feedback.md](docs/ta_feedback.md).

## Tutorial: from a fresh clone
Two paths. **A** needs no GPU and no models and takes about 10 minutes: it runs the tests and
rebuilds every table and figure in the report and slides from the committed results. **B** reruns
the experiments on a Colab T4, which takes many hours of GPU time (each notebook gives its own estimate).

### A. Check the code and rebuild the results (any laptop)
```
git clone https://github.com/kanishkachandrakar/agentreplay.git
cd agentreplay
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q              # all pass; no GPU, models or dataset needed
python -m scripts.analyze              # RQ1: recovery, McNemar, cost, harm, figures
python -m scripts.rq                   # RQ2 and RQ3 against labels/final.csv
python -m scripts.error_analysis       # the report's error analysis
git status --short results/tables      # empty: the rebuilt tables match the committed ones
```
Tested from a fresh clone with Python 3.13 (2026-12-06): the rebuilt tables match the committed
ones byte for byte. The figures may differ slightly in pixels from one machine to another, so
`git status` can list them as modified; that is expected.

Key lines to check:
- `scripts.analyze`: `Wrote results/tables/recovery_heldout.csv`, and in that file
  `agentreplay_cap1,1,50,11,0.22,0.12,0.34`.
- `scripts.rq`: the RQ2 table's `8B forward` row has accuracy `0.52`.
- `scripts.error_analysis`: `AgentReplay cap 1, then teacher-restart +fmt: 21/50 recovered;
  teacher-restart +fmt within 2 attempts: 22/50`.

Where each reported number comes from:

| Result | File | Command |
|---|---|---|
| RQ1 recovery with 95% CIs | `results/tables/recovery_heldout.csv` | `scripts.analyze` |
| RQ1 paired tests (McNemar, Holm) | `results/tables/mcnemar_heldout.csv` | `scripts.analyze` |
| Cost per task (tokens, LLM calls, tool calls, seconds) | `results/tables/cost_heldout.csv` | `scripts.analyze` |
| Harm on correct runs | `results/tables/harm_heldout.csv` | `scripts.analyze` |
| Figures | `results/figures/*.png` | `scripts.analyze` |
| RQ2 localization | `results/tables/rq2.csv` | `scripts.rq` |
| RQ3 by failure category, oracle step | `results/tables/rq3.csv` | `scripts.rq` |
| Error analysis, tokens per recovery | `results/tables/error_analysis_heldout.csv`, `tokens_per_recovery_heldout.csv` | `scripts.error_analysis` |

### B. Rerun the experiments (Colab T4)
Each notebook installs Ollama 0.40.16, pulls the frozen models, checks their IDs, and says how long
it takes. Run them in this order, each in a T4 runtime:
1. `notebooks/pilot.ipynb`: the worker on 50 dev questions; its 19 failures are the dev set.
2. `notebooks/baselines.ipynb`: restart and error-only on the 19 dev failures.
3. `notebooks/diagnose.ipynb`: diagnose, repair and replay on dev (prompt tuning; prompts are
   frozen at git tag `prompts-v3-frozen`).
4. `notebooks/heldout_and_teacher.ipynb`: the held-out worker run (180 questions, 50 failures),
   teacher-restart on dev, and the format check on the dev baselines.
5. `notebooks/heldout_baselines.ipynb`: the three baselines and their format check on the 50
   held-out failures.
6. `notebooks/graph.ipynb`: the repair loop (dev, held-out cap 1 and cap 3, harm mode), and in
   Part C the held-out ablations (oracle step, format check off).

Then label the held-out failures (`docs/labeling_guide.md`, `scripts/agreement.py`,
`scripts/finalize_labels.py`) and run path A's last three commands. Outputs at temperature 0 can
differ across Ollama versions (see `CHANGES.md`, 2026-12-03), so pin 0.40.16 as the notebooks do.

To run the demo: [Demo setup](#demo-setup) and [Run the demo](#run-the-demo).

## Layout
```
agentreplay/   data.py (DABench + splits), agent.py (worker + traces),
               executor.py (sandboxed steps), scoring.py (closed-form scoring),
               replay.py (replay from a repaired step), baselines.py (restart, error-only, teacher-restart), diagnose.py (find the faulty step, repair it),
               checks.py (no-op, whole-task and answer-format checks),
               voting.py (2-of-3 vote), graph.py (the LangGraph repair loop)
scripts/       run_pilot.py, run_baselines.py, run_repair.py, inspect_repair.py,
               show_trace.py, agreement.py, localization.py, format_check_baselines.py,
               run_graph.py, run_oracle_step.py, demo_latency.py, finalize_labels.py,
               analyze.py (RQ1), rq.py (RQ2, RQ3), error_analysis.py
demo/          app.py (the Streamlit demo page), backend.py (its backend), saved/ (diagnoses for
               fast mode), traces/ (the demo tasks' pilot traces), sample_inputs.json
notebooks/     pilot.ipynb, baselines.ipynb, diagnose.ipynb, heldout_and_teacher.ipynb,
               heldout_baselines.ipynb, graph.ipynb, demo_server.ipynb (Colab)
labels/        dev_key.csv (dev practice key), adjudication.csv, final.csv (held-out ground truth)
docs/          labeling_guide.md, label_sheet_template.csv, ta_feedback.md,
               prompt_log.md (prompt versions and dev results), demo_latency.md (demo timings: T4 dry run, laptop),
               demo_recording.md (how to record the backup demo video)
tests/         unit tests, no GPU needed (python -m pytest tests -q)
results/       run outputs (traces are git-ignored; summaries are committed)
CHANGES.md     deviations from the proposal, with reasons
```

## Run the pilot
Open `notebooks/pilot.ipynb` in Colab with a T4 GPU and run all cells. Locally, with
[Ollama](https://ollama.com) running and `ollama pull qwen3:8b` done:
```
pip install -r requirements.txt
python -m scripts.run_pilot --model qwen3:8b --n 50
```
The held-out run (all 180 questions; rerun the same command to resume) is in
`notebooks/heldout_and_teacher.ipynb`, or locally:
```
python -m scripts.run_pilot --split heldout --run_dir <folder>
```

## Run the baselines
Open `notebooks/baselines.ipynb` in Colab with a T4 GPU and run all cells. Locally, with Ollama
running and the frozen `qwen3:8b` pulled:
```
python -m scripts.run_baselines --method restart --attempts 5
python -m scripts.run_baselines --method error_only --attempts 3 --traces_dir <folder with the pilot's trace_<id>.json files>
python -m scripts.run_baselines --method teacher_restart --attempts 3
python -m scripts.format_check_baselines --dir <folder with the rows and the <method>/ trace folders>
```

Teacher-restart (needs `qwen3:14b` pulled) and the format check also run in `notebooks/heldout_and_teacher.ipynb`.

## Run the diagnoser
Open `notebooks/diagnose.ipynb` in Colab with a T4 GPU and run all cells. Locally, with Ollama
running, `qwen3:14b` and the frozen `qwen3:8b` pulled:
```
python -m scripts.run_repair --traces_dir <folder with the pilot's trace_<id>.json files> --prompt forward
python -m scripts.run_repair --traces_dir <...> --diagnose_only --prompt backward
python -m scripts.run_repair --traces_dir <...> --diagnose_only --diagnoser_model qwen3:8b
```
The teacher (`--diagnoser_model`, default `qwen3:14b` with num_ctx 16384) names the faulty step
(a step number, `FINAL` or `NONE`) and rewrites it; the frozen 8B worker replays from there at
temperature 0. A deterministic check (no LLM, no gold) sends answers that break the task's
`@name[value]` format to an answer-line fix, before repair and again after replay.
Output goes to `results/repair/<pilot run>/<diagnoser>_<prompt>_<prompt version>/`:
`diagnoses.jsonl`, `repairs.jsonl`, `replays.jsonl`, `format_fixes.jsonl`, `outcomes.jsonl`
(one final row per task) and `summary.json`. v1 results are in the folders without a version
suffix. `--diagnose_only` writes only the diagnoses, for voting; `--no_format_check` turns the
format check off (ablation). Re-running a command resumes it. Prompt versions and their dev
results: [docs/prompt_log.md](docs/prompt_log.md).

**The format check on other outputs** (e.g. baseline attempts, any trace with the pilot's
layout). `format_fix` routes one answer and, for a format-only failure, does the FINAL repair:
```python
from agentreplay.diagnose import format_fix
d = format_fix(task, trace, final_answer)          # routing only, no model calls
d = format_fix(task, trace, final_answer, teacher) # also repairs format-only failures
d["route"]            # "format_check" (FINAL repair applies) or "diagnosis"
d["reason"]           # format_only, not_format_only, well_formed or no_answer
d["repaired_answer"]  # the FINAL-repaired answer, or None
```
`trace` supplies the printed outputs; `final_answer` is the answer checked (it need not be
`trace["final_answer"]`). No gold is used. To score a repaired answer, replay it with
`replay(task, trace, None, repaired_answer=d["repaired_answer"])` and score the result.

## Run the loop
The repair loop is a LangGraph `StateGraph` ([agentreplay/graph.py](agentreplay/graph.py)):

```mermaid
flowchart LR
    S([start]) --> D[diagnose<br/>14B forward, 14B backward, 8B forward]
    D --> V[vote<br/>2 of 3 agree on faulty_step]
    V -- abstain --> E([end])
    V -- step or FINAL --> R[repair<br/>teacher rewrites the voted step]
    R --> P[replay<br/>frozen 8B worker, temperature 0]
    P --> C[check<br/>format check + scorer, no LLM]
    C -- recovered --> E
    C -- format fix due --> R
    C -- "attempt < cap" --> R
    C -- cap reached --> E
```

- **Attempt 1** is the current single-attempt repair: the teacher at temperature 0 and the v3
  format-check routing (a format-only failure goes to the FINAL repair). A code repair whose
  replayed answer breaks the format gets one FINAL repair in the same attempt.
- **Attempts 2–3** re-repair the same voted step with the teacher at temperature 0.7 (seed =
  attempt number), told the failed replay's final answer and last error.
- **oracle** mode runs on scorer-marked failures with the frozen prompts ("marked incorrect");
  the scorer ends the loop when a replay is correct. **harm** mode runs on every trace, correct
  or failed, with neutral wording ("this run's answer has not been checked"); diagnosers may
  answer `NONE`, a repair runs only if the vote names a step or FINAL, and the scorer is used
  only afterwards to count wrong→right fixes and right→wrong breaks. Gold answers are never
  shown to a model.

`vote()` comes from [agentreplay/voting.py](agentreplay/voting.py). With Ollama running, `qwen3:14b` and the frozen `qwen3:8b` pulled:
```
python -m scripts.run_graph --mode oracle --attempt_cap 1 --traces_dir <folder with the pilot's trace_<id>.json files>
python -m scripts.run_graph --mode oracle --attempt_cap 3 --extend_from results/graph/dev_oracle_cap1 --traces_dir <...>
python -m scripts.run_graph --mode harm --attempt_cap 1 --traces_dir <...>
python -m scripts.run_graph --split heldout --mode oracle --attempt_cap 1 --traces_dir <held-out traces>
python -m scripts.run_graph --split heldout --mode harm --attempt_cap 1 --harm_sample 50 --traces_dir <held-out traces>
```
`--attempt_cap 1` gives the primary metric, `3` the upper bound. `--split` defaults to dev; the
held-out split runs only with an explicit `--split heldout`. The runner calls the graph's node
functions phase by phase across tasks (each diagnoser on every task, every vote, then every
repair, replay and check of an attempt), so the T4 never swaps models per task; a test checks
that this gives the same results as the graph. Output goes to
`results/graph/<split>_<mode>_cap<k>/`: `states/task_<id>.json` (saved after every node;
re-running the command resumes), `outcomes.jsonl` and `summary.json`. `--harm_sample N` (harm mode only) runs every failed task plus N
correct tasks drawn with a fixed seed (`--harm_seed`, default 0), into `..._cap<k>_sample<N>/`;
the seed and the sampled IDs are saved in `run_config.json`. `--extend_from <cap-1 folder>` (with `--attempt_cap 3`) reuses a finished cap-1
run's attempt 1, which is at temperature 0, and runs attempts 2–3 only for the tasks it did not recover.
The cap-1 folder must have the same settings and model IDs. It is recorded in `run_config.json`.

One task through the graph (the demo):
```python
from agentreplay import graph as g
models = g.Models(diagnosers=[(teacher, "forward"), (teacher, "backward"), (worker_as_diagnoser, "forward")],
                  teacher=lambda attempt: g.teacher_llm("qwen3:14b", attempt), worker=worker)
state = g.run_task(task, trace, models, mode="oracle", attempt_cap=3)
state["status"], g.outcome(state)
```

## Demo setup
The demo's models run on a Colab T4, reached from the Mac through a tunnel. There are three
options, in order: ngrok, then a Cloudflare quick tunnel, then Ollama on the Mac.
The dry run on 2026-12-03 used ngrok, and everything went through the UI. Lead with **575** (code
repair, 132.7 s in full mode), then **643** (format fix, about 54 s in fast mode). 759 is still in the
picker, but it is not recovered on 0.40.16. All timings: [docs/demo_latency.md](docs/demo_latency.md).

1. About 30 minutes before the slot, open [notebooks/demo_server.ipynb](notebooks/demo_server.ipynb)
   in Colab (T4 GPU) and run steps 1–2. They install Ollama 0.40.16 as `graph.ipynb` does, pull both
   models and check the frozen IDs. No GitHub token is needed.
2. Open the tunnel (step 3):
   - **ngrok (first choice), step 3a.** Paste your ngrok authtoken when asked (free account:
     dashboard.ngrok.com → Your Authtoken). It is never saved or printed. The cell prints
     `export OLLAMA_HOST=https://<random>.ngrok-free.app` in large text.
   - **Cloudflare quick tunnel (second choice), step 3b, only if 3a failed.** No account is needed,
     but quick tunnels are often rate-limited from Colab (HTTP 429). It prints a
     `https://<random>.trycloudflare.com` URL.
3. Run step 4: one warm-up prompt to each model through the tunnel (8B first, 14B last, so the 14B
   stays loaded). It ends by printing `/api/ps`: the loaded model and its `expires_at`. Then, on the Mac:
   ```
   export OLLAMA_HOST=<the URL the notebook printed>
   python -m demo.backend 575 --mode fast     # check_ollama() runs first
   ```
4. Leave the notebook's last cell (the heartbeat) running and its tab open until the demo is over.
   It reports Ollama and the tunnel every minute. Afterwards: Runtime → Disconnect and delete runtime.

**Third choice, if neither tunnel works:** use Ollama on the Mac:
`export OLLAMA_HOST=http://localhost:11434`. The fast path takes about 4.5 min per task there. Run
`backend.warmup()` (or the page's **Warm up** button) first.

To record the backup video of the demo, follow [docs/demo_recording.md](docs/demo_recording.md).
Backup demo video (task 575 in full mode, then 643 in fast mode): [https://drive.google.com/drive/u/0/folders/1_MFfA8L-9zhZOi0Phtx7Vw3O8RWCEtul]

Demo recording (7 min): https://drive.google.com/file/d/1_3__dADNkCbIpnHC_cQDeEoOoKb4W89Z/view?usp=sharing

The tunnel URL is public and has no password, so don't share it. It changes whenever the tunnel
restarts. ngrok's free tier can show a browser warning page. For ngrok hosts only, the demo's Ollama
client sends `ngrok-skip-browser-warning: true`, so API calls get through. Cloudflare ends a request
that gets no answer within about 100 s, which is why the notebook warms both models up first.

## Run the demo
From the repo root on the Mac:
```
source .venv/bin/activate
pip install -r requirements.txt               # once: adds streamlit 1.67.0
export OLLAMA_HOST=https://<random>.trycloudflare.com   # from demo_server.ipynb; or http://localhost:11434
streamlit run demo/app.py
```
Expected output:
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
```
The browser opens the page. The sidebar shows a green Ollama box ("Ollama 0.40.16 at …: qwen3:8b
500a1f067a9f, qwen3:14b bdbd181c33f2 (frozen IDs)") and the host in use. Pick a task (575, the default;
643; or 759) and a mode, press **Warm up** once, then **Run**. The sidebar shows "Last warm-up HH:MM"
for that Ollama host, kept by the Streamlit server (it survives task and mode changes, reconnects and
reloads). It is information only: **Run** never waits for it. **Keep warm** (on by default) pings the
14B with a one-token prompt every 4 minutes while the page is open, and every model call from the
demo sends `keep_alive=60m`, so Ollama keeps the model loaded between runs. **fast** shows the saved diagnoses and vote
with a "saved from the frozen run" badge and runs repair, replay and check live. **full** also runs
the three diagnoses live. The page shows each phase with a spinner, then a check mark and its
seconds. It also shows the diagnosis and vote cards, the repair next to the original step, the
replayed steps as they run, the verdict (the gold answer appears only after scoring) and the cost.

The traces of the three demo tasks are in `demo/traces/`, so no Drive folder is needed.
`AGENTREPLAY_TRACES` overrides that folder.

Troubleshooting:
- **Red box: "Ollama is not reachable at …"**: the server isn't running at `OLLAMA_HOST`. On Colab,
  check that the notebook's heartbeat says `tunnel up`. If the tunnel is down, rerun step 3 and export
  the new URL. On the Mac, run `ollama serve`. Then press **Recheck**.
- **"… has ID …, but the frozen ID is …"** or **"Ollama has no model named …"**: run
  `ollama pull qwen3:8b` / `qwen3:14b` on the machine that runs Ollama. If the ID still differs, the tag
  was updated upstream, and that model must not be used for the demo.
- **"Can't load task …: No trace_<id>.json in …"**: `AGENTREPLAY_TRACES` points somewhere without
  that file. Unset it to use `demo/traces/`.
- **"Lost the connection to Ollama … during repair"**: the tunnel or server dropped mid-run.
  Check the heartbeat, then press **Run** again. Cloudflare also cuts off a request that runs past
  about 100 s, so warm up first.
- **The first run is slow**: the models are loading. Press **Warm up** before the demo.
- **Port 8501 in use**: `streamlit run demo/app.py --server.port 8502`.
- **First start without `data/InfiAgent/`**: the backend clones DABench once (needs internet).

## Demo backend
[demo/backend.py](demo/backend.py) runs one task through the loop live for the demo UI. It calls
graph.py's node functions and routing with run_graph's models, so the demo is the evaluated
pipeline (oracle mode, attempt cap 1), not a copy of it.

```python
from demo import backend
backend.check_ollama()   # {"ok", "message", ...}: Ollama reachable, qwen3:8b and qwen3:14b at the frozen IDs
backend.warmup()         # one throwaway prompt to each model, 8B first and 14B last
backend.keep_warm()      # a one-token prompt to the 14B (the page's Keep warm toggle)
backend.run_live(759, mode="fast", on_progress=print)
```
or from the shell: `python -m demo.backend 759 --mode fast [--warmup]`.

- `on_progress` gets `{phase, status, seconds, payload}` after every phase: each diagnoser's
  step, category and reason; the vote; the repaired code or answer; each replayed step as it runs
  (`status: "step"`); the replay; and the check (correct, bucket). A format fix is its own
  repair, replay and check. The last event is `end`, with `graph.outcome()`.
- `mode="full"` runs the three diagnosers live. `mode="fast"` loads the saved diagnoses and vote
  from `demo/saved/task_<id>.json` (sent with `saved: true`) and runs repair, replay and check live.
  Saved states exist for the three tasks in [demo/sample_inputs.json](demo/sample_inputs.json):
  575 (code repair), 643 (format fix) and 759 (recovered on the dev run with Ollama 0.40.19,
  not on the pinned 0.40.16).
- Errors are events with `status: "error"` and a message, never exceptions: Ollama not running or
  dropping mid-run, a model missing or not at its frozen ID, a missing trace or saved file.
- Environment: `OLLAMA_HOST` (default `http://localhost:11434`) and `AGENTREPLAY_TRACES`, the
  folder with the worker's `trace_<id>.json` files (default: `demo/traces/`, the committed dev pilot traces of the demo tasks). See
  [.env.example](.env.example).

## Final labels
```
python -m scripts.finalize_labels labels/labels_KC_heldout.csv labels/labels_SR_heldout.csv labels/adjudication.csv
```
Prints exact agreement and Cohen's kappa, then writes `labels/final.csv` (`labeler` = `final`, one
row per held-out failure): the shared label where both labelers agree, and `proposed_final` from the
adjudication sheet for every disagreement. It refuses to write if the adjudication sheet does not
cover exactly the disagreements, or if a label breaks the guide's rules. Adjudicated rows are
marked `unsure`, as are agreed rows where either labeler was unsure.

## Analyze the results
```
python -m scripts.analyze                # held-out
python -m scripts.analyze --split dev
```
Reads every method's committed results and writes `results/tables/per_task_<split>.csv`: one
row per method and task, with recovered, tokens, seconds, LLM calls and tool calls. The methods are
AgentReplay cap 1 and cap 3, and each baseline at 1 attempt and within k, with and without the
format check (baselines also within 3 attempts, next to AgentReplay cap 3). From it, in
`results/tables/`:
- `cost_<split>.csv`: mean tokens, LLM calls, tool calls and seconds per task for every method.
- `recovery_<split>.csv`: recovered runs and recovery rate per method, with a percentile bootstrap
  95% CI over tasks (10,000 resamples, seed 0). `max_attempts` is the attempt budget, so AgentReplay
  cap 1 reads against the `@1` rows and cap 3 against the `@3` rows.
- `mcnemar_<split>.csv`: exact McNemar tests on the paired per-task outcomes, every method against
  AgentReplay cap 1, plus AgentReplay cap 3 against each baseline's `@3` row. `p` is unadjusted;
  `p_holm` is Holm-adjusted over all the rows of the table as one family, so it is conservative.
- `harm_<split>.csv`: harm mode, the runs the loop fixed and broke and how many correct and failed
  runs it edited. Held-out harm mode is the 50 failures plus 50 sampled correct runs (seed 0), so
  `break_rate` (broken / correct before) is per sampled correct run, not per run in the split.

and two figures in `results/figures/`: `recovery_<split>.png` (recovery with CIs, one panel per
attempt budget) and `recovery_vs_tokens_<split>.png` (recovery against mean tokens per task, log
scale).

RQ2 and RQ3 against the adjudicated labels, and the error analysis in the report (no GPU):
```
python -m scripts.rq                     # results/tables/rq2.csv, rq3.csv
python -m scripts.error_analysis         # results/tables/error_analysis_heldout.csv, tokens_per_recovery_heldout.csv
```
`rq2.csv`: faulty-step accuracy of each diagnoser and the 2-of-3 vote against `labels/final.csv`,
with abstention rates and the same accuracy without the benchmark_issue runs. `rq3.csv`: recovery
by the final label's category for every method, including the oracle-step run.
`error_analysis_heldout.csv`: AgentReplay cap 1 runs and recoveries by what the vote decided (the
labeled step, another step, or abstain), overall and per category. `tokens_per_recovery_heldout.csv`:
mean tokens per task × tasks / recovered runs, per method. It also prints AgentReplay cap 1 followed
by teacher-restart +fmt against two teacher-restart +fmt attempts.

The oracle-step ablation (repair at the human-labeled step; GPU, `graph.ipynb` Part C) is
`python -m scripts.run_oracle_step --split heldout --labels labels/final.csv --traces_dir <held-out traces>`,
written to `results/oracle_step/heldout/`.

## Data
DABench is downloaded at runtime from the InfiAgent repository and is not stored here. The
code is Apache-2.0 and the data is CC BY-NC 4.0. Source, the CSV-grouped split and what is
committed: [data/README.md](data/README.md).

## Frozen models
- Worker: `qwen3:8b` via Ollama, model ID `500a1f067a9f`, temperature 0, seed 0, num_ctx 8192, frozen 2026-11-06.
- Teacher: `qwen3:14b` via Ollama, model ID `bdbd181c33f2`, num_ctx 16384. Temperature 0 for the diagnoses and
  repair attempt 1; 0.7 (seed = attempt number) for repair attempts 2–3 and in the teacher-restart baseline.
- Both IDs are Ollama's 4-bit Q4_K_M builds (the `qwen3:8b-q4_K_M` and `qwen3:14b-q4_K_M` tags).
  All held-out runs use Ollama 0.40.16.
- Pilot (50 dev questions): 38% failure rate, 18.1 s and 3.4 steps per question on average
  (`results/pilot/qwen3-8b_20261106-0703/summary.json`).

## Results so far
- Baselines on the 19 failed dev runs (Colab T4, 2026-11-12): restart fixes 15.8% on attempt 1
  and 31.6% within 3 attempts (6.2k tokens per attempt); error-only fixes 21.1% and 31.6%
  (7.7k tokens per attempt). Details: `results/baselines/qwen3-8b_20261106-0703/README.md`.
- Diagnose → repair → replay on the same 19 runs (teacher `qwen3:14b`, ID `bdbd181c33f2`, forward
  prompt, one attempt; Colab T4, 2026-11-15), code and format recoveries counted separately:
  - Prompts v1: 4/19 by code repair (2 caused by the repair; 252 is a scoring artifact and 649
    incidental) and 1/19 by a format (`FINAL`) fix; 7.5k tokens per task.
  - Prompts v2: 4/19 by code repair (3 caused by the repair; 649 incidental) and 3/19 by a
    format fix, all through the deterministic format check; 1 abstention; 7.2k tokens per task.
  - Prompts v3 (frozen, git tag `prompts-v3-frozen`): 4/19 by code repair (575, 590, 649, 656;
    649 is incidental and 590 trivial, as its target column is constant) and 5/19 by a format
    fix (214, 254, 447, 451, 643); 1 abstention; 7.6k tokens per task. The format gains are on
    the tasks v3 was tuned on, so dev overstates what to expect on held-out.
  - Faulty-step accuracy against the dev key (14 tasks), v2 and v3 (same diagnoses): 14B
    backward 10/14, 14B forward 8/14, 8B forward 6/14, 2-of-3 majority 8/14.

  Rows and summaries: `results/repair/qwen3-8b_20261106-0703/` (v2 and v3 in the `*_v2` and
  `*_v3` folders).
  Details: [docs/prompt_log.md](docs/prompt_log.md).

- Held-out worker run (Colab T4, 2026-11-17, frozen worker, temperature 0): 50 of 180 questions
  failed (27.8%: 36 wrong value, 9 step limit, 5 bad format). These 50 failures are the
  evaluation set. Summary: `results/heldout/qwen3-8b_heldout/summary.json`.
- Baselines with the same format check as the repair method (dev, 2026-11-17): one-attempt
  recovery rises from 3/19 to 6/19 for restart, 4/19 to 8/19 for error-only, and 7/19 to 9/19 for
  teacher-restart (qwen3:14b from scratch, 5.8k tokens per attempt), level with the repair
  method's 9/19. Details: `results/baselines/qwen3-8b_20261106-0703/README.md`.


- Repair loop with voting (`agentreplay/graph.py`: three diagnoses, 2-of-3 vote, repair, replay,
  check; prompts v3, frozen teacher and worker IDs, Colab T4). Rows and summaries are in
  `results/graph/`:
  - Dev, oracle, attempt cap 1 (2026-12-01, Ollama 0.40.19, a validation run before the version
    pin): 10/19 recovered (4 by code repair, 6 by format fixes), 2 abstained at the vote, 11.4k
    tokens per task. The vote adds task 759 over v3's single diagnoser (checked by hand: genuine), but that recovery
    does not reproduce on the pinned Ollama 0.40.16.
  - **Held-out, oracle, attempt cap 1** (the primary metric; 2026-12-02, Ollama 0.40.16): **11/50
    recovered (22%)**: 6 by code repair and 5 by format fixes. 14/50 (28%) abstained at the vote.
    Per task: 9.4k tokens, 5.0 LLM calls, 40 s.
  - Held-out, oracle, attempt cap 3 (the upper bound; extends the cap-1 run): 12/50 (24%). The one
    extra recovery is task 124, by code repair at attempt 3. Per task: 15.0k tokens, 8.3 LLM calls,
    78 s.
  - Held-out, harm mode (50 failed + 50 correct runs, seed 0; not told which runs failed): 73/100
    abstained at the vote and 27 were repaired (11 correct runs, 16 failed runs). 2 failed runs were
    fixed (522, 554) and no correct run was broken, so 50 → 52 of 100 correct. 6.7k tokens and 24 s per task.
  - Held-out baselines on the same 50 failures (3 attempts each): at 1 attempt restart 7, error-only 6
    and teacher-restart 15 of 50 (8, 10 and 15 with the format check); within 3 attempts 12, 13 and
    22 (16, 18 and 23). No difference with AgentReplay is significant after Holm (smallest adjusted
    p 0.14). Per recovered run, AgentReplay cap 1 spends 42.5k tokens and teacher-restart +fmt 17.2k.
    Tables: `results/tables/recovery_heldout.csv`, `mcnemar_heldout.csv`, `cost_heldout.csv`.
  - RQ2 (`results/tables/rq2.csv`): the labeled faulty step is found by 14B forward in 36% of the 50
    runs, 14B backward 36%, 8B forward 52% and the 2-of-3 vote 38% (it abstains on 32%). The two
    labelers agreed on the step in 88%.
  - RQ3 (`results/tables/rq3.csv`): AgentReplay cap 1 recovers code errors 2/2, format 6/16,
    method 1/7, benchmark issue 1/6 and data handling 1/19.
  - Ablations: with the format check off, 9/50 (`results/graph/heldout_oracle_cap1_nofmt`); repaired
    at the human-labeled step, 15/50 at 3.6k tokens per task (`results/oracle_step/heldout`).
    Error analysis: `python -m scripts.error_analysis`.
  - Hand check of the six held-out code recoveries (273, 496, 521, 522, 665, 740): each scored
    answer was reproduced from the DABench data under the task's rules. Five hold. Task 521 does
    not: dropping passengers with a missing age gives 0.76, and the gold 0.78 is reachable only by
    filling in missing ages, which the task's constraints forbid. AgentReplay, error-only and
    teacher-restart all "recover" 521; removing it lowers each by one run and changes no conclusion.
