# Telecom Support Agent

A tech-support agent that troubleshoots a customer's phone over chat, built with
LangGraph and evaluated on the telecom domain of
[τ-bench](https://github.com/sierra-research/tau2-bench). In this domain the
simulated customer has their own phone tools ("toggle airplane mode", "reseat
SIM"), so the agent has to diagnose the problem *and* guide the customer through
the fix.

**Status: Phase 2.** On the 20-task `small` practice split (1 trial, single-problem tasks):
built-in `llm_agent` 50% pass^1, agent v1 85%, agent v2 100%. On 16 unseen validation tasks
with 2-9 stacked problems: baseline 6.2%, agent v2 43.8% (+37.5 points, paired 95% CI +12.5 to
+62.5). Agent v3 adds layered checklists for stacked problems. Next: the held-out 40-task test set.
Design decisions and results: `docs/design_log.md`.

## The agent

```
decide ──> check ──ok──────────────> reply / tool call
  ^          │
  └─retry────┤ rule broken: the model sees why and chooses again
             └─out of retries──> fallback (safe action)
```

* **decide** (the only LLM call): policy + *case notes* built from the conversation:
  issue type, troubleshooting steps done and still to do, policy flags.
* **check** (plain code, no LLM): guards aimed at the failures found in the baseline
  (`docs/failure_analysis.md`):
  * customer-phone actions can't be called as the agent's own tools;
  * phone numbers and IDs must come from the customer or a lookup;
  * line checks and changes must target the customer's own line (the looked-up line whose
    number the customer gave);
  * no transfer to a human until the checklist for the issue is done, unless policy
    requires it (SIM locked by PIN/PUK, a suspension that can't be lifted);
  * **approval** for account-changing actions (payment request only for a bill confirmed
    overdue, refuel at most 2 GB, no resuming a line whose contract ended). In evaluation
    these rules approve or deny; in the live app (Phase 6) a person will.
* Every reply records how many LLM calls it took and which guards fired, so summaries
  report guard activity and quota use.

| Agent name (`--agent`) | Case notes | Guards |
|---|---|---|
| `llm_agent` (tau2 baseline) | no | no |
| `support_agent` | yes | yes |
| `support_agent_notes_only` | yes | no |
| `support_agent_guards_only` | no | yes |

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

# 3. Baseline and agent on the free tier
uv run python scripts/run_eval.py --preset gemini_free --split small --name baseline_small
uv run python scripts/run_eval.py --preset gemini_free --split small --agent support_agent --name agent_v1_small

# Read conversations (failure analysis)
uv run python scripts/show_conversation.py results/runs/baseline_small --failed

# Summaries
uv run python scripts/summarize.py results/runs/baseline_small
uv run python scripts/summarize.py results/runs/baseline_small --compare results/runs/agent_v1_small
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
* **Fair comparisons.** The user simulator stays fixed (Gemini 3.5 Flash-Lite) for every
  run. Only the agent changes.

## Layout

```
configs/presets.toml    model presets (mock_offline, ollama_debug, gemini_free)
scripts/check_setup.py  environment checks
scripts/run_eval.py     runs tau2 from a preset; writes results/runs/<name>/
scripts/summarize.py    pass^k, breakdowns, bootstrap CIs, escalation, action recall
scripts/show_conversation.py  readable transcripts with reference fixes ticked
src/support_agent/tau2_entry.py  free-tier pacing and retries around tau2's LLM calls
src/support_agent/graph.py      LangGraph loop: decide -> check -> retry/fallback
src/support_agent/case_file.py  facts and checklist progress read from the conversation
src/support_agent/guards.py     the rules checked before an action is sent
src/support_agent/prompts.py    system prompt, case notes, correction note
src/support_agent/tau2_agent.py registers the agent variants with tau2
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
