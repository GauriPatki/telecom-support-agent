"""Print conversations from a run as a readable transcript, for failure analysis.

    uv run python scripts/show_conversation.py results/runs/first_try
    uv run python scripts/show_conversation.py results/runs/first_try --task roaming_disabled --trial 0
    uv run python scripts/show_conversation.py results/runs/baseline_train --failed --max-chars 400

Shows each turn (agent, customer, and both sides' tool calls with results),
then the task's reference fix actions and which of them happened.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import _calls, _args_match, results_path  # noqa: E402


def short(text, n: int) -> str:
    text = "" if text is None else str(text).replace("\r", "")
    return text if len(text) <= n else text[:n] + f" ...[{len(text) - n} more chars]"


def print_sim(sim, task, max_chars: int) -> None:
    reward = sim.reward_info.reward if sim.reward_info else None
    print("=" * 100)
    print(f"TASK  {sim.task_id}   trial {sim.trial}   reward {reward}   "
          f"ended by {getattr(sim.termination_reason, 'value', sim.termination_reason)}")
    if task and task.user_scenario and task.user_scenario.instructions:
        ins = task.user_scenario.instructions
        reason = getattr(ins, "reason_for_call", None) or ins
        print(f"CUSTOMER'S PROBLEM  {short(reason, 400)}")
    print("-" * 100)
    for msg in sim.messages:
        role = getattr(msg, "role", "?")
        role = getattr(role, "value", role)
        if role == "tool":
            who = "agent tool" if getattr(msg, "requestor", "assistant") == "assistant" else "customer tool"
            flag = " ERROR" if getattr(msg, "error", False) else ""
            print(f"    <- {who} result{flag}: {short(msg.content, max_chars)}")
            continue
        label = {"assistant": "AGENT", "user": "CUSTOMER"}.get(role, role.upper())
        meta = (msg.raw_data or {}).get("support_agent") if isinstance(getattr(msg, "raw_data", None), dict) else None
        for e in (meta or {}).get("events", []):
            args = f"({json.dumps(e['args'])})" if e.get("args") else ""
            print(f"    [guard] {e['type']} {e['code']}: {e.get('tool') or ''}{args}")
        if getattr(msg, "content", None):
            print(f"{label}: {short(msg.content, max_chars)}")
        for tc in getattr(msg, "tool_calls", None) or []:
            print(f"    -> {label.lower()} calls {tc.name}({json.dumps(tc.arguments)})")
    if task and task.evaluation_criteria and task.evaluation_criteria.actions:
        calls = _calls(sim.messages)
        print("-" * 100)
        print("REFERENCE FIX ACTIONS")
        for a in task.evaluation_criteria.actions:
            done = any(tc.name == a.name and str(tc.requestor) == str(a.requestor)
                       and _args_match(a, tc.arguments) for tc in calls)
            print(f"  [{'x' if done else ' '}] {a.requestor}: {a.name}({json.dumps(a.arguments)})")
    if sim.reward_info and sim.reward_info.env_assertions:
        print("FINAL-STATE CHECKS")
        for ea in sim.reward_info.env_assertions:
            ok = getattr(ea, "met", None)
            fn = getattr(getattr(ea, "env_assertion", None), "func_name", "?")
            print(f"  [{'x' if ok else ' '}] {fn}")
    print()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--task", default=None, help="Only tasks whose id contains this text")
    p.add_argument("--trial", type=int, default=None)
    p.add_argument("--failed", action="store_true", help="Only conversations that failed")
    p.add_argument("--limit", type=int, default=5, help="Max conversations to print")
    p.add_argument("--max-chars", type=int, default=600, help="Truncate long messages")
    args = p.parse_args()

    from tau2.data_model.simulation import Results

    results = Results.load(results_path(args.run))
    tasks = {t.id: t for t in results.tasks}
    shown = 0
    for sim in results.simulations:
        if args.task and args.task not in sim.task_id:
            continue
        if args.trial is not None and sim.trial != args.trial:
            continue
        reward = sim.reward_info.reward if sim.reward_info else 0.0
        if args.failed and abs(reward - 1.0) < 1e-6:
            continue
        print_sim(sim, tasks.get(sim.task_id), args.max_chars)
        shown += 1
        if shown >= args.limit:
            break
    if not shown:
        print("No conversations matched.")


def _ensure_utf8_mode() -> None:
    if os.name == "nt" and not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


if __name__ == "__main__":
    _ensure_utf8_mode()
    main()
