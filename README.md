# Telecom Support Agent

A tech-support agent that troubleshoots a customer's phone over chat, built with
LangGraph and evaluated on the telecom domain of
[τ-bench](https://github.com/sierra-research/tau2-bench). In this domain the
simulated customer has their own phone tools ("toggle airplane mode", "reseat
SIM"), so the agent has to diagnose the problem *and* guide the customer through
the fix.

**Status: Phase 0, baseline.** The LangGraph agent, guardrails, approval gate, MCP
tools and deployment come in later phases.

## Setup (Windows, PowerShell)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/):
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Put this project and τ-bench side by side in one folder:
   ```
   projects\
     tau2-bench\               <- git clone https://github.com/sierra-research/tau2-bench
     telecom-support-agent\    <- this repo
   ```
   After cloning τ-bench, record its version so results stay reproducible:
   `git -C ..\tau2-bench rev-parse HEAD` (put the hash in your notes/README).
3. In `telecom-support-agent\`:
   ```powershell
   uv sync                       # creates .venv with Python 3.12 and installs tau2
   copy .env.example .env        # then paste your free Gemini key into .env
   uv run python scripts/check_setup.py
   uv run python scripts/check_setup.py --ping   # one tiny request per Gemini model
   ```
   Free Gemini key: https://aistudio.google.com/apikey. Your daily limits per model
   are shown at https://aistudio.google.com/rate-limit.

## Running evaluations

```powershell
# 1. Plumbing check, offline (canned replies, scores are always 0)
uv run python scripts/run_eval.py --preset mock_offline --split small --num-tasks 2

# 2. Optional: one task on the local Ollama model (close other apps first)
ollama pull qwen2.5:3b
uv run python scripts/run_eval.py --preset ollama_debug --split small --num-tasks 1

# 3. Baseline on the free tier
uv run python scripts/run_eval.py --preset gemini_free --split small --name baseline_small
uv run python scripts/run_eval.py --preset gemini_free --split train --name baseline_train

# Read conversations (failure analysis)
uv run python scripts/show_conversation.py results/runs/baseline_small --failed

# Summaries
uv run python scripts/summarize.py results/runs/baseline_small
uv run python scripts/summarize.py results/runs/baseline_train --compare results/runs/<next_run>
```

* **Daily quota ran out mid-run?** Run the exact same command again the next day.
  Finished conversations are kept; conversations that failed on a rate limit are
  counted as infrastructure errors, left out of every score, and re-run.
* **Free-tier pacing.** Runs go through `support_agent/tau2_entry.py`, which spaces
  calls to each model under its requests-per-minute limit (`rpm` in the preset),
  waits and retries a single call on 429/503 errors, and stops cleanly when a daily
  quota is used up.
* **The test split is locked.** `--split test` needs `--allow-test`. All tuning
  happens on `train`; the 40 test tasks are run once at the end with 4 trials.
* **No surprise bills.** `run_eval.py` removes OpenAI/Anthropic keys from the run's
  environment unless a preset asks for them, and uses substring scoring so no paid
  judge model is ever called. Telecom is scored only on the final phone and account
  state, so the only LLM calls are the agent and the simulated customer.
* **Fair comparisons.** The user simulator stays fixed (Gemini 3.5 Flash) for every
  run. Only the agent changes.

## Layout

```
configs/presets.toml    model presets (mock_offline, ollama_debug, gemini_free)
scripts/check_setup.py  environment checks
scripts/run_eval.py     runs tau2 from a preset; writes results/runs/<name>/
scripts/summarize.py    pass^k, breakdowns, bootstrap CIs, escalation, action recall
scripts/show_conversation.py  readable transcripts with reference fixes ticked
src/support_agent/tau2_entry.py  free-tier pacing and retries around tau2's LLM calls
src/support_agent/      the agent (Phase 2 onward)
tests/                  metric tests: uv run pytest
results/runs/<name>/    manifest.json (how the run was made) + tau2/results.json
```

## Metrics

| Metric | Meaning |
|---|---|
| pass^k | Chance that all k independent attempts at a task succeed (reliability, not luck) |
| pass^1 95% CI | Bootstrap over tasks |
| By issue type / persona / stacked problems | Where the agent breaks |
| Escalation | Transfers to a human, split by whether the task expected one |
| Action recall | Share of the reference fixes that actually happened |
| Paired comparison | Run B minus run A on the same tasks, with a bootstrap CI |
