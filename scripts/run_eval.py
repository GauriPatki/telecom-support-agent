"""Run a tau2-bench telecom evaluation from a named model preset.

Every run is saved under results/runs/<name>/ together with a manifest.json
that records exactly how it was produced, so a number in the README can always
be traced back to its run.

Re-running the same command resumes the run: finished conversations are kept
and only missing ones (including those that failed on a rate limit or an
exhausted daily quota) are run again. On a free tier, run it again the next
day until the summary shows no infrastructure errors.

Examples
    python scripts/run_eval.py --preset mock_offline --split small --num-tasks 2
    python scripts/run_eval.py --preset ollama_debug --split small --num-tasks 1
    python scripts/run_eval.py --preset gemini_free --split small --name baseline_small
    python scripts/run_eval.py --preset gemini_free --split train --trials 1 --name baseline_train
    python scripts/run_eval.py --preset gemini_free --split test --trials 4 \\
        --name final_test --allow-test
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESETS_FILE = ROOT / "configs" / "presets.toml"
RUNS_DIR = ROOT / "results" / "runs"
TAU2_SUBDIR = "tau2"  # tau2's own output folder inside each run folder

# Keys that would let a misconfigured run reach a paid API. They are removed
# from the environment of every run unless the preset names them, so a mistake
# fails loudly instead of charging a card.
PAID_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "XAI_API_KEY", "DEEPSEEK_API_KEY")

# telecom: the original policy. telecom-workflow: the paper's step-by-step
# workflow policy (an ablation we compare against later).
DOMAINS = ("telecom", "telecom-workflow")
SPLITS = ("small", "train", "test", "base")


def load_presets() -> dict:
    with open(PRESETS_FILE, "rb") as f:
        return tomllib.load(f)


def build_env(preset: dict) -> dict[str, str]:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    env = dict(os.environ)
    needed = set(preset.get("needs_env", []))
    for key in PAID_KEYS:
        if key not in needed:
            env.pop(key, None)
    env.update(preset.get("dummy_env", {}))
    missing = [k for k in needed if not env.get(k)]
    if missing:
        sys.exit(f"Missing {', '.join(missing)}. Add it to .env (see .env.example).")
    # UTF-8 mode for the tau2 process: on Windows, tau2's file reads would
    # otherwise use cp1252 and crash on its policy files.
    env["PYTHONUTF8"] = "1"
    # Per-model requests-per-minute limits for the pacing wrapper.
    env["SUPPORT_AGENT_RPM"] = json.dumps(preset.get("rpm", {}))
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def build_command(args: argparse.Namespace, preset: dict, save_to: Path) -> list[str]:
    cmd = [
        sys.executable, "-m", "support_agent.tau2_entry", "run",
        "--domain", args.domain,
        "--task-split-name", args.split,
        "--num-trials", str(args.trials),
        "--agent", args.agent,
        "--agent-llm", preset["agent_llm"],
        "--agent-llm-args", json.dumps(preset.get("agent_llm_args", {})),
        "--user-llm", preset["user_llm"],
        "--user-llm-args", json.dumps(preset.get("user_llm_args", {})),
        # Telecom is scored on the final device/account state only. Substring
        # scoring guarantees no paid LLM judge is ever called.
        "--communicate-scorer", "substring",
        "--max-concurrency", str(args.concurrency),
        "--seed", str(args.seed),
        # tau2 writes <dir>/results.json; resume without an interactive prompt.
        "--save-to", str(save_to / TAU2_SUBDIR),
        "--auto-resume",
    ]
    if args.num_tasks:
        cmd += ["--num-tasks", str(args.num_tasks)]
    if args.task_ids:
        cmd += ["--task-ids", *args.task_ids]
    return cmd


def write_manifest(save_to: Path, args: argparse.Namespace, preset_name: str,
                   preset: dict, cmd: list[str]) -> None:
    manifest_path = save_to / "manifest.json"
    history = []
    if manifest_path.exists():
        history = json.loads(manifest_path.read_text()).get("invocations", [])
    history.append(datetime.now(timezone.utc).isoformat(timespec="seconds"))
    manifest = {
        "name": save_to.name,
        "preset": preset_name,
        "preset_config": {k: v for k, v in preset.items() if k != "dummy_env"},
        "domain": args.domain,
        "split": args.split,
        "trials": args.trials,
        "num_tasks": args.num_tasks,
        "task_ids": args.task_ids,
        "agent": args.agent,
        "seed": args.seed,
        "command": cmd[3:],  # drop the interpreter path
        "invocations": history,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))


def _ensure_utf8_mode() -> None:
    """Re-run this script in Python's UTF-8 mode on Windows.

    tau2 reads its policy and task files without naming an encoding, so on
    Windows Python falls back to cp1252 and fails on non-ASCII characters.
    """
    if os.name == "nt" and not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


def main() -> None:
    presets = load_presets()
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", required=True, choices=sorted(presets))
    p.add_argument("--split", default="small", choices=SPLITS)
    p.add_argument("--domain", default="telecom", choices=DOMAINS)
    p.add_argument("--agent", default="llm_agent",
                   help="llm_agent (baseline), support_agent, support_agent_notes_only, support_agent_guards_only")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--num-tasks", type=int, default=None)
    p.add_argument("--task-ids", nargs="+", default=None)
    p.add_argument("--task-file", type=Path, default=None,
                   help="Text file with one task id per line (# comments allowed), "
                        "e.g. configs/validation_tasks.txt")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Parallel conversations. Keep at 1-2 on free tiers.")
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--name", default=None, help="Run folder name under results/runs/")
    p.add_argument("--allow-test", action="store_true",
                   help="Required for --split test. Tune on train; touch test once.")
    p.add_argument("--dry-run", action="store_true", help="Print the command only")
    args = p.parse_args()

    if args.task_file:
        lines = (ROOT / args.task_file if not args.task_file.is_absolute() else args.task_file).read_text(
            encoding="utf-8").splitlines()
        args.task_ids = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    if args.split == "test" and not args.allow_test:
        sys.exit("The test split is for final numbers only. Add --allow-test if you mean it.")

    preset = presets[args.preset]
    name = args.name or (
        f"{datetime.now():%Y%m%d_%H%M}_{args.preset}_{args.domain}_{args.split}"
    )
    save_to = RUNS_DIR / name
    cmd = build_command(args, preset, save_to)

    print(f"Preset : {args.preset} - {preset.get('description', '')}")
    print(f"Run    : {save_to}")
    if args.dry_run:
        print("Command:", " ".join(cmd[1:]))
        return

    env = build_env(preset)
    save_to.mkdir(parents=True, exist_ok=True)
    write_manifest(save_to, args, args.preset, preset, cmd)
    result = subprocess.run(cmd, env=env, cwd=ROOT)
    if result.returncode == 75:
        print("\nStopped: daily free-tier quota reached. Run the same command tomorrow to continue.")
        print(f"Partial summary:  uv run python scripts/summarize.py {save_to}")
    elif result.returncode == 0:
        print(f"\nSummarize with:  uv run python scripts/summarize.py {save_to}")
    else:
        print(f"\nThe run stopped with an error (exit code {result.returncode}); see the message above.")
    sys.exit(result.returncode)


if __name__ == "__main__":
    _ensure_utf8_mode()
    main()
