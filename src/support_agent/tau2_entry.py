"""Run the tau2 CLI with free-tier-friendly pacing and retries.

Free API tiers limit requests per minute per model (Gemini's free tier allowed
only 5 per minute on its Flash model in our first run). tau2's own retry waits a
few seconds and then restarts the whole conversation, which wastes quota. This
wrapper sits around every LLM call tau2 makes and:

  * spaces calls to each model so they stay under its requests-per-minute limit
    (limits come from the SUPPORT_AGENT_RPM environment variable, a JSON map
    from model name to limit, set by scripts/run_eval.py from the preset);
  * on a 429 rate limit, or a 500/503 "busy" error, waits as long as the API
    asks (or backs off) and retries that single call instead of the whole
    conversation;
  * on an exhausted *daily* quota, stops the run cleanly. Finished
    conversations are already saved; rerun the same command the next day.

Usage (normally via scripts/run_eval.py):
    python -m support_agent.tau2_entry run --domain telecom ...
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time

SAFETY = 0.9  # use 90% of the published per-minute limit
MAX_ATTEMPTS = 8
DAILY_QUOTA_EXIT_CODE = 75

_locks: dict[str, threading.Lock] = {}
_next_slot: dict[str, float] = {}
_guard = threading.Lock()


def _limits() -> dict[str, float]:
    raw = os.getenv("SUPPORT_AGENT_RPM", "")
    return {k: float(v) for k, v in json.loads(raw).items()} if raw else {}


def _wait_for_slot(model: str, rpm: float) -> None:
    interval = 60.0 / (rpm * SAFETY)
    with _guard:
        lock = _locks.setdefault(model, threading.Lock())
    with lock:
        now = time.monotonic()
        start = max(now, _next_slot.get(model, 0.0))
        _next_slot[model] = start + interval
    if start > now:
        time.sleep(start - now)


def _retry_delay(err: Exception, attempt: int) -> float:
    text = str(err)
    m = re.search(r"retry in ([\d.]+)s", text) or re.search(r'"retryDelay":\s*"(\d+)s"', text)
    if m:
        return float(m.group(1)) + 2.0
    return min(5.0 * 2 ** attempt, 120.0)


def _is_daily_quota(err: Exception) -> bool:
    text = str(err)
    return "PerDay" in text or "per day" in text.lower()


def _is_retryable(err: Exception) -> bool:
    name = type(err).__name__
    text = str(err)
    return (
        name in {"RateLimitError", "ServiceUnavailableError", "InternalServerError",
                 "APIConnectionError", "Timeout"}
        or any(code in text for code in ('"code": 429', '"code": 503', '"code": 500'))
    )


def install() -> None:
    import tau2.utils.llm_utils as llm_utils

    limits = _limits()
    original = llm_utils.completion

    def paced_completion(*args, **kwargs):
        model = kwargs.get("model") or (args[0] if args else "")
        kwargs["num_retries"] = 0  # retries are handled here, with proper waits
        for attempt in range(MAX_ATTEMPTS):
            if model in limits:
                _wait_for_slot(model, limits[model])
            try:
                return original(*args, **kwargs)
            except Exception as err:  # noqa: BLE001 - re-raised below when not retryable
                if _is_daily_quota(err):
                    print(f"\n[support_agent] Daily quota reached for {model}. Finished "
                          "conversations are saved. Run the same command again tomorrow "
                          "to continue.", file=sys.stderr, flush=True)
                    os._exit(DAILY_QUOTA_EXIT_CODE)
                if not _is_retryable(err) or attempt == MAX_ATTEMPTS - 1:
                    raise
                delay = _retry_delay(err, attempt)
                print(f"[support_agent] {model}: {type(err).__name__}, waiting {delay:.0f}s "
                      f"(attempt {attempt + 1}/{MAX_ATTEMPTS})", file=sys.stderr, flush=True)
                time.sleep(delay)
        raise RuntimeError("unreachable")

    llm_utils.completion = paced_completion


def main() -> None:
    install()
    from support_agent.tau2_agent import register

    register()
    from tau2.cli import main as tau2_main

    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
