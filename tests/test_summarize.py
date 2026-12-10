"""Checks for the metric code in scripts/summarize.py (no API calls)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import summarize as S  # noqa: E402


def make_df(rows):
    base = {"duration_s": 1.0, "agent_cost": None, "user_cost": None,
            "n_agent_tool_calls": 1, "n_user_tool_calls": 1, "transferred": False,
            "transfer_expected": False, "action_recall": 1.0, "persona": "None",
            "agent_llm_calls": 1, "guard_events": {},
            "n_subtasks": 1}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_parse_task_id():
    p = S.parse_task_id("[mms_issue]airplane_mode_on|bad_wifi_calling[PERSONA:Hard]")
    assert p == {"intent": "mms_issue", "n_subtasks": 2, "persona": "Hard"}
    assert S.parse_task_id("[service_issue]lock_sim_card_pin")["persona"] == "None"


def test_pass_hat_k_matches_definition():
    assert S.pass_hat_k(4, 4, 4) == 1.0
    assert S.pass_hat_k(4, 2, 1) == 0.5
    assert S.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert S.pass_hat_k(4, 3, 4) == 0.0


def test_infra_errors_are_excluded_and_counted():
    df = make_df([
        {"task_id": "[service_issue]a", "trial": 0, "termination": "user_stop", "success": True, "intent": "service_issue"},
        {"task_id": "[service_issue]a", "trial": 1, "termination": "infrastructure_error", "success": False, "intent": "service_issue"},
        {"task_id": "[mms_issue]b", "trial": 0, "termination": "user_stop", "success": False, "intent": "mms_issue"},
    ])
    s = S.summarize(df)
    assert s["infra_errors"] == 1
    assert s["scored_sims"] == 2
    assert s["overall"]["pass^1"] == 0.5
    assert s["by_intent"]["service_issue"]["pass^1"] == 1.0


def test_paired_compare():
    a = make_df([{"task_id": f"[x]{i}", "trial": 0, "termination": "user_stop",
                  "success": i < 2, "intent": "x"} for i in range(4)])
    b = make_df([{"task_id": f"[x]{i}", "trial": 0, "termination": "user_stop",
                  "success": i < 3, "intent": "x"} for i in range(4)])
    c = S.compare(a, b)
    assert c["common_tasks"] == 4
    assert c["diff_B_minus_A"] == 0.25
    assert c["tasks_B_better"] == 1 and c["tasks_B_worse"] == 0
