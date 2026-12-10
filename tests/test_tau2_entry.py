"""Checks for the free-tier pacing wrapper (no API calls)."""

import time

import pytest

from support_agent import tau2_entry as T

MINUTE_429 = ('{"error": {"code": 429, "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", '
              '"message": "Please retry in 0.01s."}}')
DAY_429 = '{"error": {"code": 429, "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}'


class RateLimitError(Exception):
    pass


@pytest.fixture
def patched(monkeypatch):
    import tau2.utils.llm_utils as llm_utils

    calls = []
    script = []

    def fake_completion(*args, **kwargs):
        calls.append((time.monotonic(), kwargs))
        outcome = script.pop(0) if script else "ok"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm_utils, "completion", fake_completion)
    monkeypatch.setattr(T, "_next_slot", {})
    return llm_utils, calls, script


def test_per_minute_429_retries_the_single_call(patched, monkeypatch):
    llm_utils, calls, script = patched
    monkeypatch.setenv("SUPPORT_AGENT_RPM", "{}")
    script.append(RateLimitError(MINUTE_429))
    monkeypatch.setattr(T, "_retry_delay", lambda err, attempt: 0.0)
    T.install()
    assert llm_utils.completion(model="m", messages=[]) == "ok"
    assert len(calls) == 2
    assert calls[-1][1]["num_retries"] == 0


def test_retry_delay_reads_the_api_hint():
    assert T._retry_delay(Exception("Please retry in 33.2s."), 0) == pytest.approx(35.2)
    assert T._retry_delay(Exception("boom"), 1) == 10.0


def test_daily_quota_is_recognized():
    assert T._is_daily_quota(Exception(DAY_429))
    assert not T._is_daily_quota(Exception(MINUTE_429))


def test_non_retryable_errors_are_raised(patched, monkeypatch):
    llm_utils, calls, script = patched
    monkeypatch.setenv("SUPPORT_AGENT_RPM", "{}")
    script.append(ValueError("bad request"))
    T.install()
    with pytest.raises(ValueError):
        llm_utils.completion(model="m", messages=[])
    assert len(calls) == 1


def test_calls_are_spaced_to_the_rpm_limit(patched, monkeypatch):
    llm_utils, calls, script = patched
    monkeypatch.setenv("SUPPORT_AGENT_RPM", '{"m": 600}')  # 0.1s apart / 0.9 safety
    T.install()
    for _ in range(3):
        llm_utils.completion(model="m", messages=[])
    gaps = [b[0] - a[0] for a, b in zip(calls, calls[1:])]
    assert all(g >= 0.1 for g in gaps)
