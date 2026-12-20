"""Summarize one tau2 telecom run, or compare two runs.

Reports what the project's write-up needs:
  - pass^k for every k the run supports, with a bootstrap 95% CI on pass^1
  - the same broken down by issue type, by customer persona and by how many
    problems were stacked into the task (the paper's difficulty proxy)
  - escalation: how often the agent transferred to a human, and whether those
    transfers were the expected ones
  - action recall: share of the reference fix actions that actually happened
  - how conversations ended, cost and duration
  - infrastructure errors (rate limits, exhausted quota). These are left out of
    every score; resume the run to fill them in.

Usage
    python scripts/summarize.py results/runs/baseline_small
    python scripts/summarize.py results/runs/baseline_train --compare results/runs/v1_train

Several runs of the same agent (for example one trial per day) can be pooled by listing them;
their conversations are combined as extra trials of the same tasks:
    python scripts/summarize.py results/runs/test_base_t1 results/runs/test_base_t2 \
        --compare results/runs/test_v3_t1 results/runs/test_v3_t2

The summary is also written to <run>/summary.json.
"""

from __future__ import annotations

import argparse
import sys
import os
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TASK_ID_RE = re.compile(r"^\[(?P<intent>[^\]]+)\](?P<subtasks>[^\[]*)(?:\[PERSONA:(?P<persona>[^\]]+)\])?$")
TRANSFER_TOOL = "transfer_to_human_agents"
INFRA = "infrastructure_error"
N_BOOT = 10_000


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def results_path(run: Path) -> Path:
    run = Path(run)
    if run.is_file():
        return run
    for candidate in (run / "tau2" / "results.json", run / "results.json"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"No results.json found in {run}")


def parse_task_id(task_id: str) -> dict:
    m = TASK_ID_RE.match(task_id)
    if not m:
        return {"intent": "unknown", "n_subtasks": None, "persona": "None"}
    subtasks = [s for s in m.group("subtasks").split("|") if s]
    return {
        "intent": m.group("intent"),
        "n_subtasks": len(subtasks),
        "persona": m.group("persona") or "None",
    }


def _calls(messages) -> list:
    out = []
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            out.append(tc)
    return out


def action_recall(expected: list, calls: list) -> float | None:
    """Share of reference actions (same tool, requestor and arguments) that occurred."""
    if not expected:
        return None
    hit = 0
    for a in expected:
        for tc in calls:
            if (tc.name == a.name and str(tc.requestor) == str(a.requestor)
                    and _args_match(a, tc.arguments)):
                hit += 1
                break
    return hit / len(expected)


def _args_match(action, got: dict) -> bool:
    keys = action.compare_args if action.compare_args is not None else list(action.arguments)
    return all(got.get(k) == action.arguments.get(k) for k in keys)


def _agent_meta(messages) -> tuple[int, dict]:
    """LLM calls made by the agent and guard events (support_agent only)."""
    calls, events = 0, Counter()
    for m in messages:
        if str(getattr(m, "role", "")) != "assistant":
            continue
        meta = (m.raw_data or {}).get("support_agent") if isinstance(m.raw_data, dict) else None
        if meta:
            calls += meta.get("llm_calls", 1)
            for e in meta.get("events", []):
                events[f"{e['type']}:{e['code']}"] += 1
        else:
            calls += 1
    return calls, dict(events)


def load_run(run: Path) -> pd.DataFrame:
    from tau2.data_model.simulation import Results

    results = Results.load(results_path(run))
    tasks = {t.id: t for t in results.tasks}
    rows = []
    for sim in results.simulations:
        task = tasks.get(sim.task_id)
        expected = list(task.evaluation_criteria.actions or []) if task and task.evaluation_criteria else []
        calls = _calls(sim.messages)
        agent_calls = [c for c in calls if str(c.requestor) == "assistant"]
        user_calls = [c for c in calls if str(c.requestor) == "user"]
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        llm_calls, guard = _agent_meta(sim.messages)
        rows.append({
            "task_id": sim.task_id,
            "trial": sim.trial,
            "termination": getattr(sim.termination_reason, "value", sim.termination_reason),
            "success": abs(reward - 1.0) < 1e-6,
            "duration_s": sim.duration,
            "agent_cost": sim.agent_cost,
            "user_cost": sim.user_cost,
            "n_agent_tool_calls": len(agent_calls),
            "n_user_tool_calls": len(user_calls),
            "transferred": any(c.name == TRANSFER_TOOL for c in agent_calls),
            "transfer_expected": any(a.name == TRANSFER_TOOL for a in expected),
            "action_recall": action_recall(expected, calls),
            "agent_llm_calls": llm_calls,
            "guard_events": guard,
            **parse_task_id(sim.task_id),
        })
    df = pd.DataFrame(rows)
    df.attrs["info"] = {
        "agent_llm": results.info.agent_info.llm if results.info.agent_info else None,
        "user_llm": results.info.user_info.llm if results.info.user_info else None,
        "domain": results.info.environment_info.domain_name if results.info.environment_info else None,
        "num_trials": results.info.num_trials,
        "num_tasks_in_run": len(results.tasks),
    }
    return df


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def pass_hat_k(n: int, c: int, k: int) -> float:
    """Probability that k independent trials of a task all succeed (tau-bench)."""
    return math.comb(c, k) / math.comb(n, k)


def per_task(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("task_id")
    return pd.DataFrame({
        "n": g["success"].size(),
        "c": g["success"].sum(),
        "intent": g["intent"].first(),
        "persona": g["persona"].first(),
        "n_subtasks": g["n_subtasks"].first(),
    })


def pass_table(tasks: pd.DataFrame, max_k: int) -> dict[str, float]:
    return {
        f"pass^{k}": float(np.mean([pass_hat_k(n, c, k) for n, c in zip(tasks.n, tasks.c)]))
        for k in range(1, max_k + 1)
    }


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile CI of the mean, resampling tasks (the unit we generalize over)."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(df: pd.DataFrame, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if df.empty:
        return {"info": df.attrs.get("info", {}), "infra_errors": 0, "scored_sims": 0}
    infra = int((df.termination == INFRA).sum())
    ok = df[df.termination != INFRA]
    if df.empty or ok.empty:
        return {"info": df.attrs.get("info", {}), "infra_errors": infra, "scored_sims": 0}

    tasks = per_task(ok)
    max_k = int(tasks.n.min())
    task_rate = (tasks.c / tasks.n).to_numpy(dtype=float)

    def breakdown(col: str) -> dict:
        out = {}
        for key, sub in tasks.groupby(col):
            out[str(key)] = {"tasks": int(len(sub)), **pass_table(sub, max_k)}
        return out

    transfers = ok[ok.transferred]
    expected = ok[ok.transfer_expected]
    recall_vals = ok.action_recall.dropna()

    return {
        "info": df.attrs.get("info", {}),
        "scored_sims": int(len(ok)),
        "scored_tasks": int(len(tasks)),
        "infra_errors": infra,
        "trials_per_task_used": max_k,
        "overall": pass_table(tasks, max_k),
        "pass^1_ci95": bootstrap_ci(task_rate, rng),
        "by_intent": breakdown("intent"),
        "by_persona": breakdown("persona"),
        "by_n_subtasks": breakdown("n_subtasks"),
        "escalation": {
            "transfer_rate": float(ok.transferred.mean()),
            "transfers_when_expected": float(expected.transferred.mean()) if len(expected) else None,
            "transfers_when_not_expected": float(ok[~ok.transfer_expected].transferred.mean())
            if (~ok.transfer_expected).any() else None,
            "precision": float(transfers.transfer_expected.mean()) if len(transfers) else None,
        },
        "action_recall_mean": float(recall_vals.mean()) if len(recall_vals) else None,
        "termination": dict(Counter(ok.termination)),
        "mean_agent_tool_calls": float(ok.n_agent_tool_calls.mean()),
        "mean_user_tool_calls": float(ok.n_user_tool_calls.mean()),
        "mean_duration_s": float(ok.duration_s.mean()),
        "mean_agent_llm_calls": float(ok.agent_llm_calls.mean()),
        "guard_events_total": dict(sum((Counter(g) for g in ok.guard_events), Counter())),
        "mean_agent_cost_usd": _mean_or_none(ok.agent_cost),
        "mean_user_cost_usd": _mean_or_none(ok.user_cost),
    }


def _mean_or_none(s: pd.Series):
    s = s.dropna()
    return float(s.mean()) if len(s) else None


def compare(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0) -> dict:
    """Paired comparison of pass^1 on the tasks both runs scored."""
    rng = np.random.default_rng(seed)
    ta = per_task(a[a.termination != INFRA])
    tb = per_task(b[b.termination != INFRA])
    common = ta.index.intersection(tb.index)
    if len(common) == 0:
        return {"common_tasks": 0}
    ra = (ta.loc[common].c / ta.loc[common].n).to_numpy(dtype=float)
    rb = (tb.loc[common].c / tb.loc[common].n).to_numpy(dtype=float)
    diff = rb - ra
    lo, hi = bootstrap_ci(diff, rng)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "common_tasks": int(len(common)),
        "pass^1_A": float(ra.mean()),
        "pass^1_B": float(rb.mean()),
        "diff_B_minus_A": float(diff.mean()),
        "diff_ci95": (lo, hi),
        "share_of_bootstrap_diffs_above_0": float((boot > 0).mean()),
        "tasks_B_better": int((diff > 0).sum()),
        "tasks_B_worse": int((diff < 0).sum()),
    }


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #

def _pct(x) -> str:
    return "  n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:5.1f}%"


def print_summary(name: str, s: dict) -> None:
    info = s.get("info", {})
    print(f"\n=== {name} ===")
    print(f"agent: {info.get('agent_llm')}   user sim: {info.get('user_llm')}   domain: {info.get('domain')}")
    print(f"scored: {s.get('scored_sims', 0)} conversations over {s.get('scored_tasks', 0)} tasks"
          f"   infrastructure errors (excluded, resume to fill): {s['infra_errors']}")
    if not s.get("scored_sims"):
        return
    lo, hi = s["pass^1_ci95"]
    print("\nOverall: " + "   ".join(f"{k} {_pct(v)}" for k, v in s["overall"].items())
          + f"   (pass^1 95% CI {_pct(lo)} to {_pct(hi)})")
    for title, key in [("By issue type", "by_intent"), ("By persona", "by_persona"),
                       ("By number of stacked problems", "by_n_subtasks")]:
        print(f"\n{title}:")
        for group, row in s[key].items():
            ks = "   ".join(f"{k} {_pct(v)}" for k, v in row.items() if k.startswith("pass"))
            print(f"  {group:<20} tasks {row['tasks']:>3}   {ks}")
    e = s["escalation"]
    print(f"\nEscalation: transferred in {_pct(e['transfer_rate'])} of conversations;"
          f" when a transfer was expected {_pct(e['transfers_when_expected'])},"
          f" when it was not {_pct(e['transfers_when_not_expected'])}")
    print(f"Action recall (reference fixes performed): {_pct(s['action_recall_mean'])}")
    print(f"Ended by: {s['termination']}")
    print(f"Mean tool calls  agent {s['mean_agent_tool_calls']:.1f}  user {s['mean_user_tool_calls']:.1f}"
          f"   mean duration {s['mean_duration_s']:.0f}s")
    print(f"Agent LLM calls per conversation: {s['mean_agent_llm_calls']:.1f} (what the daily quota counts)")
    if s["guard_events_total"]:
        print("Guard events: " + ", ".join(f"{k} {v}" for k, v in sorted(s["guard_events_total"].items())))
    if s["mean_agent_cost_usd"] is not None:
        print(f"Mean cost per conversation  agent ${s['mean_agent_cost_usd']:.4f}"
              f"  user ${s['mean_user_cost_usd'] or 0:.4f} (list price; $0 on a free tier)")


def _ensure_utf8_mode() -> None:
    """Re-run this script in Python's UTF-8 mode on Windows.

    tau2 reads its policy and task files without naming an encoding, so on
    Windows Python falls back to cp1252 and fails on non-ASCII characters.
    """
    if os.name == "nt" and not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


def load_runs(runs: list[Path]) -> pd.DataFrame:
    """Load one run, or pool several runs of the same agent as extra trials."""
    frames = []
    for i, run in enumerate(runs):
        df = load_run(run)
        info = df.attrs.get("info", {})
        df["trial"] = df["trial"] + 1000 * i  # keep trials distinct across pooled runs
        df["source_run"] = Path(run).name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    agents = {f.attrs.get("info", {}).get("agent_llm") for f in frames}
    users = {f.attrs.get("info", {}).get("user_llm") for f in frames}
    if len(agents) > 1 or len(users) > 1:
        raise SystemExit(f"Refusing to pool runs with different models: agent {agents}, user {users}")
    out.attrs["info"] = {**info, "pooled_runs": [Path(r).name for r in runs]}
    return out


def _label(runs: list[Path]) -> str:
    return " + ".join(Path(r).name for r in runs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, nargs="+", help="Run folder(s); several are pooled as trials")
    p.add_argument("--compare", type=Path, nargs="+", default=None,
                   help="Second run(s) (B). Reports B minus A on shared tasks.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df_a = load_runs(args.run)
    s_a = summarize(df_a, args.seed)
    print_summary(_label(args.run), s_a)
    if len(args.run) == 1:
        out = Path(args.run[0]) if Path(args.run[0]).is_dir() else Path(args.run[0]).parent
        (out / "summary.json").write_text(json.dumps(s_a, indent=2, default=str))

    if args.compare:
        df_b = load_runs(args.compare)
        print_summary(_label(args.compare), summarize(df_b, args.seed))
        c = compare(df_a, df_b, args.seed)
        print(f"\n=== {_label(args.compare)} minus {_label(args.run)} "
              f"(paired, {c['common_tasks']} shared tasks) ===")
        if c["common_tasks"]:
            lo, hi = c["diff_ci95"]
            print(f"pass^1: {_pct(c['pass^1_A'])} -> {_pct(c['pass^1_B'])}"
                  f"   difference {100 * c['diff_B_minus_A']:+.1f} points"
                  f" (95% CI {100 * lo:+.1f} to {100 * hi:+.1f})")
            print(f"tasks better: {c['tasks_B_better']}   worse: {c['tasks_B_worse']}")


if __name__ == "__main__":
    _ensure_utf8_mode()
    main()
