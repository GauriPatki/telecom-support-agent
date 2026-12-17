# Design log

A running record of what was built, why, and what the measurements showed. Each entry is
written when the decision is made, so the final write-up can be assembled from it.

---

## 1. Choosing the project

**Decision:** Project 5, a multi-step tool-using agent evaluated on τ-bench (sierra-research/tau2-bench).

**Why:**
- The resume lists LangGraph and LangChain, but no project showed an agent that calls tools, keeps state and recovers from errors. That is the main skill gap for junior AI engineer roles.
- τ-bench simulates customer support with tools, policies and escalation, which matches the help-desk job (resolving tickets, escalating, writing knowledge-base articles).
- Evaluation rigor (bootstrap confidence intervals from the earlier retriever project) carries over to metrics such as pass^k.
- Other options overlapped existing projects (enterprise search ~ RAG retriever; summarization/QA ~ Smart Script) or needed GPU budget.

## 2. Choosing the telecom domain

**Decision:** telecom instead of retail or airline.

**Why:**
- **Free scoring.** Telecom tasks are scored only on the final phone and account state. Retail needs a paid LLM judge on 112 of 114 tasks; airline uses an LLM check of what the agent said.
- **Dual control.** The simulated customer has their own phone tools; the agent must diagnose and *guide* the customer. This matches real tech support.
- **Headroom.** In the τ²-bench paper, telecom is the hardest domain (best model about half of tasks on the first try).
- **Clean splits.** 114 tasks: `small` 20, `train` 74, `test` 40. `small` shares no tasks with `train` or `test`, so it serves as the development set and `test` stays held out.

## 3. Keeping it free

**Decision:** Gemini free tier through LiteLLM; Ollama only for local debugging; no paid judge.

**Why and how:**
- The only real cost in telecom is LLM calls for the agent and the simulated customer.
- Groq's free tier was reported to drop to 100 requests per model per day (Dec 2026), too few for an eval run.
- The laptop (i5-12450H, 16 GB RAM, integrated graphics, no NVIDIA GPU, RAM usually near full) can run only small local models slowly, so Ollama (qwen2.5:3b) is limited to debugging.
- Free hosting options: Cloud Run free tier (needs a billing account) or Hugging Face Spaces.

## 4. Evaluation harness (Phase 0)

**Built:** `scripts/run_eval.py`, `scripts/summarize.py`, `scripts/check_setup.py`, `scripts/show_conversation.py`, presets in `configs/presets.toml`.

**Design choices and why:**
- **Presets** (mock_offline, ollama_debug, gemini_free) so every run is reproducible by name.
- **manifest.json per run** records the exact command and settings, so any number can be traced to its run.
- **Spend guard:** paid API keys are removed from the run's environment unless a preset asks for them; substring scoring guarantees no paid judge model is called.
- **Test-split lock:** `--split test` requires `--allow-test`. Tuning happens on `small`; `test` is run once at the end.
- **Resume:** rerunning the same command keeps finished conversations and reruns missing ones.
- **Metrics:** pass^k (all k tries succeed: reliability, not luck), pass^1 with a bootstrap 95% CI over tasks, breakdowns by issue type, persona and number of stacked problems, escalation (transfers when expected vs not), action recall (share of reference fixes performed), termination reasons, agent LLM calls per conversation (what the free quota counts).
- **Paired comparison:** run B minus run A on the same tasks with a bootstrap CI, because both runs face the same tasks.
- **Infrastructure errors** (rate limits, exhausted quota) are excluded from scores and rerun on resume.

## 5. Setup problems solved

| Problem | Cause | Fix |
|---|---|---|
| tau2 failed to import on Python 3.13 | `audioop` removed in 3.13 | Pin Python 3.12 (`.python-version`) |
| `UnicodeDecodeError` on Windows | tau2 reads policy files without an encoding; Windows defaults to cp1252 | Scripts re-run themselves in Python UTF-8 mode; tau2 subprocess gets `PYTHONUTF8=1` |
| Gemini 2.5 models returned 404 | No longer offered to new users | Switched to Gemini 3.x models |
| Possible Gemini 3 400 errors in multi-step tool use | Gemini 3 requires "thought signatures" to be passed back | Verified LiteLLM keeps them in the tool-call ID and tau2 preserves it; `check_setup.py --ping` runs a real two-step tool exchange to prove it |

## 6. Free-tier rate limits

**Problem:** Free tier allowed 5 requests/minute on the Flash model; tau2's own retry restarted *whole conversations*, wasting quota.

**Built:** `src/support_agent/tau2_entry.py`, a wrapper around every LLM call tau2 makes:
- spaces calls per model under its requests-per-minute limit (90% safety margin);
- on 429/503 errors, waits as long as the API asks and retries *that call only*;
- on an exhausted daily quota, stops the run cleanly (finished conversations are saved; resume the next day).

## 7. Choosing the simulated customer

**Problem:** `gemini-3.5-flash` actually ran as Gemini 3.6 Flash with only **20 requests/day**, enough for about 2 conversations.

**Decision:** agent = Gemini 3.1 Flash-Lite, customer = Gemini 3.5 Flash-Lite. Both allow 15 requests/minute and 500/day, with separate quotas. The customer model is the newer one, because simulator mistakes would be blamed on the agent.

**Rule kept for all comparisons:** the simulated customer never changes; only the agent does. The earlier `first_try` run (different customer model) is not comparable and is excluded.

## 8. Baseline (Phase 1)

**Run:** `baseline_small`, built-in `llm_agent`, 20 tasks, 1 trial.

| Metric | Value |
|---|---|
| pass^1 | **50%** (95% CI 30–70%) |
| By issue | MMS 1/6, mobile data 5/8, no service 4/6 |
| Transfers | 11 of 20; both expected ones made, plus **9 unnecessary** (of 18 that needed none) |
| Action recall | 52.5% |
| Agent LLM calls / conversation | 16.9 |

**Failure analysis** of the 10 failures (`docs/failure_analysis.md`):
- F1 called the customer's phone actions as its own tools: 10 of 10
- F2 read its own "Tool not found" errors as a system outage and transferred: 9 of 10
- F4 invented a phone number for the first lookup (even `"unknown"`): 9 of 10
- F8 looked up the wrong line first: 8 of 10, and caused the `data_usage_exceeded` failure
- F7 gave several instructions at once: 2 complaints
- F5/F6 missed evidence already retrieved; never asked whether the customer was abroad

## 9. The agent, version 1 (Phase 2)

**Built:** a LangGraph graph per turn: `decide` → `check` → (done | retry | fallback).

- **decide** is the only LLM call. The prompt is the policy plus **case notes** computed from the conversation: issue type, troubleshooting steps done and remaining, policy flags.
- **check** is plain code (no LLM, so no quota and fully explainable). Each guard targets a measured failure:
  - `unknown_tool` (F1): only the agent's own tools can be called;
  - `made_up_id` (F4): phone numbers and IDs must come from the customer or a lookup;
  - `early_transfer` (F2/F3): no transfer until the issue's checklist is done, unless policy requires it (SIM locked by PIN/PUK, suspended line whose contract ended); after 2 blocks a transfer goes through so the agent cannot loop;
  - `approval`: policy rules on account-changing actions (payment request only for a bill confirmed overdue, refuel at most 2 GB, never resume a line whose contract ended). This is the human sign-off point: rules decide in evaluation, a person will decide in the live app.
- **retry:** the model sees why its action was rejected and chooses again (at most 2 retries per turn).
- **fallback:** a still-invalid action becomes a safe one.
- **Why the graph does not execute tools:** tau2 (evaluation) or the MCP server (live app) executes them, so the same decision logic serves both.
- **Ablation variants** registered with tau2: `support_agent`, `support_agent_notes_only`, `support_agent_guards_only`.
- Each reply records its LLM calls and guard events, so summaries report guard activity and quota use.
- The checklists come from the tau2 tech-support manual (service, mobile data, MMS).

**Smoke test (2 tasks):** 2/2 passed, but **20 LLM calls per conversation**, mostly retries after blocked phone-action calls.

**Change: rewrite instead of retry.** A phone-action tool call already states the agent's intent, so code turns it into a one-step instruction to the customer, including its settings (e.g. `grant_app_permission(app_name=messaging, permission=storage)`). No extra LLM call. Trade-off: fix in code when intent is clear, ask the model again only when it is not. Switchable (`rewrite_device_calls`) so its effect can be measured.

## 10. Version 1 results

**Run:** `agent_v1_small`, same 20 tasks, same customer model, 1 trial.

| Metric | Baseline | v1 |
|---|---|---|
| pass^1 | 50% | **85%** (95% CI 70–100%) |
| Paired difference | | **+35 points** (95% CI +5 to +65); 9 tasks better, 2 worse |
| MMS | 1/6 | **6/6** |
| No service | 4/6 | **6/6** |
| Mobile data | 5/8 | 5/8 |
| Unnecessary transfers | 9 of 18 | **4 of 18** |
| Action recall | 52.5% | **85%** |
| Runs ended by errors | 1 | 0 |
| Agent LLM calls / conversation | 16.9 | **14.1** |

Guard events: 41 phone-action calls rewritten, 23 invented IDs blocked, 1 early transfer blocked, 3 fallbacks asking for the phone number.

**Caveat:** the agent was developed while looking at this same practice set, so 85% is optimistic. The reported result must come from the held-out 40-task test set.

## 11. Version 2

**v1 failures (3, all mobile data):**
- 2 × wrong line (F8): checked L1001 (555-123-2001) instead of the customer's L1002 (555-123-2002), so missed a roaming-off line and an exceeded data limit.
- 1 × roaming misread (F9): customer abroad reported "Data Roaming: No" on the phone; agent re-enabled account roaming (already on) and never asked for `toggle_roaming`.
- In all 3, the transfer gate let the handoff through because steps were only *mentioned* (F10).

**Changes:**
- `wrong_line` guard: line-specific actions (data usage, roaming, refuel, resume, suspend) must target the line whose number the customer gave; feedback names the right line or says how to find it.
- Case notes name the customer's line once found.
- Roaming step counts as done only after the abroad question; abroad and "phone roaming off" become explicit case-note flags (both account roaming and phone Data Roaming must be on).
- A guessed phone number for `get_customer_by_phone` becomes a question to the customer without a retry.
- Account IDs are left out of instructions to the customer.

**Result (`agent_v2_small`, same 20 tasks, 1 trial):**

| Metric | v1 | v2 |
|---|---|---|
| pass^1 | 85% | **100%** (20/20) |
| Paired difference | | +15 points (95% CI +0 to +30); 3 tasks better, 0 worse |
| Mobile data | 5/8 | **8/8** |
| Unnecessary transfers | 4 of 18 | **0 of 18** |
| Action recall | 85% | **100%** |
| Agent LLM calls / conversation | 14.1 | **12.4** |
| Mean duration | 105 s | 79 s |

Guard events: 47 phone-action calls rewritten, 15 guessed phone numbers turned into a question
(no retry), no early-transfer blocks needed.

## 12. The practice set is used up: moving to a validation set

**Finding:** every task in the `small` split has exactly **one** problem. The `train` and `test`
splits have 2 to 9 problems stacked in one task (test: 10 tasks with 2, 9 with 3, 8 with 4, 4 with 5,
3 with 6, 4 with 7, 2 with 9). The τ²-bench paper reports success falling sharply as the number of
required actions grows. So 100% on `small` says nothing about stacked problems, and `small` can no
longer show whether a change helps.

**Decision:** a validation set of 16 `train` tasks, 2 per problem count (2 to 9), balanced across
issue types where `train` allows (9 MMS, 5 mobile data, 2 service), drawn with a fixed seed
(`configs/validation_tasks.txt`). These tasks were never looked at during development.

**Why not go straight to `test`:** if `test` revealed a weakness and the agent were changed to fix
it, `test` would no longer be held out. Validation absorbs that development loop; `test` is run once.

**Plan:** v2 on the validation set, then the baseline on the same 16 tasks (same customer model),
then fix what fails on stacked problems, then the final `test` run.

## 13. Validation results (stacked problems, unseen tasks)

Runs `baseline_val` and `agent_v2_val`: 16 validation tasks, 1 trial, same customer model.
Both took two days of free quota; the simulated customer's daily quota ran out first, because
stacked tasks need many customer actions (13.4 customer tool calls per conversation for v2).

| Metric | Baseline | Agent v2 |
|---|---|---|
| pass^1 | 6.2% (95% CI 0–19%) | **43.8%** (95% CI 19–69%) |
| Paired difference | | **+37.5 points** (95% CI +12.5 to +62.5); 6 tasks better, 0 worse |
| MMS | 0/9 | 1/9 |
| Mobile data | 0/5 | 4/5 |
| No service | 1/2 | 2/2 |
| Transfers when none was needed | 12 of 15 | 9 of 15 |
| Action recall | 28.9% | **86.4%** |
| Runs cut off by tool errors | 3 | 0 |
| Agent LLM calls / conversation | 17.6 | 19.7 |

**What this shows:**
- The agent's gains carry over to tasks never used in development and with stacked problems.
  This is the first evidence that is not optimistic by construction.
- The gap between action recall (86%) and pass^1 (44%) means the agent performs most fixes but
  misses one or two in long chains, then transfers. The task is only solved when *every* problem is.
- MMS tasks, which stack the most problems, remain the weak spot (1 of 9).
- Unnecessary transfers are still frequent (9 of 15). The transfer rule blocked 5 attempts, but
  the checklist judged the work finished too early.

**Working hypothesis (to confirm in the transcripts):** the checklist follows the customer's main
complaint only. A stacked MMS task can also hide service problems (SIM not seated, airplane mode)
and mobile-data problems (data off, limit exceeded, roaming). The manual treats these as layers:
MMS needs mobile data, which needs service. The checklists should build on each other.

## 14. Version 3: layered checklists

**Evidence (5 of the 9 v2 validation failures, `failures_v2_val.txt`):**
- **4 of 4 MMS failures missed an exceeded data limit.** The customer's line showed 15.1 GB used
  on a 15 GB plan, in lookups the agent had already made; the reference fix was a 2 GB refuel.
  The MMS checklist had no data-usage step, so the agent fixed SIM, APN, Wi-Fi calling and
  permissions, saw "still can't send MMS", and transferred.
- **2 failures never asked whether the customer was abroad,** so roaming was never fixed. The
  case notes listed the step and the transfer rule blocked twice, but the model kept proposing a
  transfer and the third attempt went through the safety valve.
- In every failure the agent had done most of the fixes; it missed one layer.
- Hypothesis from section 13 confirmed.

**Changes:**
- **Layered checklists.** Service steps (airplane, SIM, line status) are part of the mobile-data
  checklist, and service + mobile-data steps (data switch, roaming, data usage, Data Saver, VPN,
  network mode) are part of the MMS checklist, as in the tech-support manual.
- **Data-limit flag.** Case notes state "DATA LIMIT EXCEEDED on <line>: X GB used of Y GB" once the
  line's usage and its plan's limit (plus any refuel) are known.
- **Blocked transfer -> next step.** When a transfer is blocked and the next unchecked step is a
  question for the customer, code asks that question directly (no LLM call), instead of hoping the
  model picks it up from feedback. When the next step uses the agent's own tools (data usage, line
  status), the feedback names the exact call, e.g. `get_data_usage(customer_id=C1001, line_id=L1002)`.
- **Safety valve raised** from 2 to 12 blocked transfers per conversation, enough to walk a whole
  layered checklist; policy-required transfers (SIM locked, contract ended) are never blocked.

**Caveat:** v3 was designed from validation failures, so its validation score is now optimistic
too. The 40-task `test` split remains the only untouched measure.

- v2 result on `small`; ablations (notes only, guards only, rewrite off) to show which part helped.
- Phase 4: tracing with Arize Phoenix (local, free).
- Phase 5: MCP server for the telecom tools.
- Phase 6: FastAPI app with an Approve/Reject step for account changes, Docker, deployment.
- Phase 7: final run on the 40 held-out test tasks (baseline vs final agent; 2 trials free or 4 trials paid), README results table, resume bullet.
