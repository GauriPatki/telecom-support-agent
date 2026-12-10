"""Check that everything needed for the evals is in place.

    python scripts/check_setup.py          # local checks only, no API calls
    python scripts/check_setup.py --ping   # also send one tiny request to Gemini
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, WARN, FAIL = "[ ok ]", "[warn]", "[FAIL]"
failures = 0


def report(status: str, msg: str) -> None:
    global failures
    failures += status == FAIL
    print(f"{status} {msg}")


def check_python() -> None:
    v = sys.version_info
    if (v.major, v.minor) == (3, 12):
        report(OK, f"Python {v.major}.{v.minor}")
    else:
        report(FAIL, f"Python {v.major}.{v.minor}; use 3.12 (uv picks it from .python-version)")


def check_tau2() -> None:
    try:
        from tau2.utils.utils import DATA_DIR
    except ImportError as e:
        report(FAIL, f"tau2 is not installed ({e}). Run `uv sync` in this folder.")
        return
    tasks = Path(DATA_DIR) / "tau2" / "domains" / "telecom" / "tasks.json"
    splits = tasks.with_name("split_tasks.json")
    if not tasks.exists():
        report(FAIL, f"telecom tasks not found at {tasks}. Is ../tau2-bench a full clone?")
        return
    s = json.loads(splits.read_text())
    report(OK, "tau2 telecom data: " + ", ".join(
        f"{k} {len(v)}" for k, v in s.items() if k in ("small", "train", "test")))


def check_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if os.getenv("GEMINI_API_KEY"):
        report(OK, "GEMINI_API_KEY is set")
    else:
        report(WARN, "GEMINI_API_KEY not set: only mock_offline and ollama_debug presets will work")
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        if os.getenv(key):
            report(WARN, f"{key} is set. run_eval.py hides it from runs so nothing is billed.")


def check_memory() -> None:
    try:
        import psutil
    except ImportError:
        return
    free_gb = psutil.virtual_memory().available / 2**30
    status = OK if free_gb >= 5 else WARN
    report(status, f"{free_gb:.1f} GB RAM free"
           + ("" if status == OK else ". A local 3B model needs ~3-4 GB: close browsers/apps first."))


def check_ollama() -> None:
    base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as r:
            models = [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        report(WARN, f"Ollama not reachable at {base} (only needed for the ollama_debug preset)")
        return
    if any(m.startswith("qwen2.5:3b") for m in models):
        report(OK, "Ollama running with qwen2.5:3b (used by the ollama_debug preset)")
    else:
        report(WARN, f"Ollama running but qwen2.5:3b missing. Run: ollama pull qwen2.5:3b  (have: {models})")


def preset_models() -> list[tuple[str, dict]]:
    import tomllib

    with open(ROOT / "configs" / "presets.toml", "rb") as f:
        p = tomllib.load(f)["gemini_free"]
    return [(p["agent_llm"], p.get("agent_llm_args", {})),
            (p["user_llm"], p.get("user_llm_args", {}))]


def check_signal(phone_number: str) -> str:
    """Check the cellular signal of a customer's phone.

    Args:
        phone_number: The customer's phone number.
    """
    return f"Phone {phone_number}: airplane mode ON, signal none."


def check_line(phone_number: str) -> str:
    """Check whether the customer's line is active or suspended.

    Args:
        phone_number: The customer's phone number.
    """
    return f"Line {phone_number}: active, roaming disabled."


def ping_gemini() -> None:
    """Run a short multi-step tool-calling exchange through tau2's own LLM code.

    This is the path the agent uses. Gemini 3 models reject a follow-up request
    with a 400 error if earlier tool calls lost their thought signatures, so a
    pass here means multi-step tool use will work in the evals.
    """
    from tau2.data_model.message import SystemMessage, ToolMessage, UserMessage
    from tau2.environment.tool import as_tool
    from tau2.utils.llm_utils import generate

    tools = [as_tool(check_signal), as_tool(check_line)]
    impl = {"check_signal": check_signal, "check_line": check_line}
    for model, args in preset_models():
        messages = [
            SystemMessage(role="system", content=(
                "You are a phone support agent. Always call check_signal first, "
                "then check_line, one tool at a time, before answering in one sentence.")),
            UserMessage(role="user", content="My phone 555-0100 has no service."),
        ]
        steps = 0
        try:
            for _ in range(4):
                reply = generate(model=model, messages=messages, tools=tools, **args)
                messages.append(reply)
                if not reply.tool_calls:
                    break
                for tc in reply.tool_calls:
                    steps += 1
                    messages.append(ToolMessage(
                        id=tc.id, role="tool", requestor="assistant",
                        content=impl[tc.name](**tc.arguments)))
            if steps >= 2 and reply.content:
                report(OK, f"{model}: {steps} tool calls, then answered: {reply.content[:80]!r}")
            elif steps >= 1:
                report(WARN, f"{model}: tool calls work ({steps}), but it did not finish as asked")
            else:
                report(FAIL, f"{model}: answered without calling any tool: {str(reply.content)[:120]!r}")
        except Exception as e:
            report(FAIL, f"{model} after {steps} tool call(s): {type(e).__name__}: {str(e)[:300]}")


def _ensure_utf8_mode() -> None:
    """Re-run this script in Python's UTF-8 mode on Windows.

    tau2 reads its policy and task files without naming an encoding, so on
    Windows Python falls back to cp1252 and fails on non-ASCII characters.
    """
    if os.name == "nt" and not sys.flags.utf8_mode:
        import subprocess

        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ping", action="store_true", help="Send one tiny request per Gemini model")
    args = p.parse_args()
    check_python()
    check_tau2()
    check_env()
    check_memory()
    check_ollama()
    if args.ping:
        ping_gemini()
    print("\nAll required checks passed." if not failures else f"\n{failures} check(s) failed.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    _ensure_utf8_mode()
    main()
