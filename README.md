# AgentReplay

Execution-grounded diagnosis and repair of failed LLM agent runs.
NYU CSCI-GA 3033-091 final project — Kanishka Chandrakar & Shreya Rathi.

A small open-weight worker agent answers data-analysis questions from
[InfiAgent-DABench](https://github.com/InfiAgent/InfiAgent) by writing Python step by step.
Each step is logged as a structured trace. When a run fails, AgentReplay localizes the faulty
step, repairs it, replays the run in a clean environment, and checks the answer.

## Status
- [x] Data loader with CSV-grouped dev/held-out split (77 / 180 questions)
- [x] Worker agent, sandboxed executor, trace logger, official-rule scoring
- [ ] Pilot run and model freeze
- [ ] Baselines: restart, error-only repair
- [ ] LangGraph loop: diagnose (3-agent voting) → repair → replay → check
- [ ] Evaluation and demo

## Layout
```
agentreplay/   data.py (DABench + splits), agent.py (worker + traces),
               executor.py (sandboxed steps), scoring.py (closed-form scoring)
scripts/       run_pilot.py
notebooks/     pilot.ipynb (Colab)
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

## Data
DABench is downloaded at runtime from the InfiAgent repository (Apache-2.0) and is not
stored here.

## Frozen models
- Worker: `qwen3:8b` via Ollama, model ID `500a1f067a9f`, temperature 0, seed 0, frozen 2026-11-06.
- Pilot (50 dev questions): 38% failure rate, 18.1 s and 3.4 steps per question on average
  (`results/pilot/qwen3-8b_20261106-0703/summary.json`).
