"""Checks on the action the model proposes, before it reaches the customer.

Each guard targets a failure seen in the baseline runs (docs/failure_analysis.md):

  unknown_tool      F1  model calls a customer-device action as if it were its own tool
  made_up_id        F4  model uses a phone number or ID nobody gave it
  early_transfer    F2/F3  model hands off to a human while troubleshooting steps remain
  wrong_line        F8  model checks or changes a line other than the customer's
  approval          policy rules on account-changing actions (the human sign-off
                    point; in evaluation runs the rules decide, in the live app
                    a person approves)

A guard returns feedback text. The graph shows that feedback to the model and
asks for a new action, so the fix is the model's own, informed by the rule.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from support_agent.case_file import DEVICE_ACTIONS, STEPS, CaseFile

ID_ARGS = ("phone_number", "customer_id", "line_id", "bill_id", "id")

# Agent tools that change the customer's account. These go through approval.
WRITE_ACTIONS = {"enable_roaming", "disable_roaming", "refuel_data", "resume_line",
                 "suspend_line", "send_payment_request"}
MAX_REFUEL_GB = 2.0

# Agent tools that act on one specific line: the line must be the customer's.
LINE_ACTIONS = {"get_data_usage", "enable_roaming", "disable_roaming", "refuel_data",
                "resume_line", "suspend_line"}


@dataclass
class Violation:
    code: str
    feedback: str


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _digits(s: str) -> str:
    return re.sub(r"\D", "", str(s))


def check_unknown_tool(call, agent_tool_names: set[str]) -> Violation | None:
    if call.name in agent_tool_names:
        return None
    if call.name in DEVICE_ACTIONS:
        return Violation("unknown_tool", (
            f"`{call.name}` is an action on the CUSTOMER'S PHONE, not one of your tools. "
            f"Ask the customer to do it (one action per message) and wait for their answer."))
    return Violation("unknown_tool", (
        f"`{call.name}` does not exist. Your tools are: {', '.join(sorted(agent_tool_names))}."))


def check_identifiers(call, cf: CaseFile) -> Violation | None:
    known = _norm(cf.known_text)
    known_digits = _digits(cf.known_text)
    for key in ID_ARGS:
        if key not in (call.arguments or {}):
            continue
        value = str(call.arguments[key])
        if key == "phone_number":
            ok = len(_digits(value)) >= 7 and _digits(value) in known_digits
        else:
            ok = _norm(value) in known
        if not ok:
            return Violation("made_up_id", (
                f"`{key}={value}` has not been given by the customer or returned by a tool. "
                "Never guess identifiers: ask the customer, or look it up from data you have."))
    return None


def check_line(call, cf: CaseFile) -> Violation | None:
    """Line-specific actions must target the line whose number the customer gave."""
    if call.name not in LINE_ACTIONS:
        return None
    line = str((call.arguments or {}).get("line_id", ""))
    if not cf.customer_phones or line == cf.customer_line:
        return None
    phones = ", ".join(sorted(cf.customer_phones))
    if cf.customer_line:
        return Violation("wrong_line", (
            f"{line} is not the customer's line. The customer's number ({phones}) is on "
            f"line {cf.customer_line}. Use line_id={cf.customer_line}."))
    if line in cf.line_phones:
        return Violation("wrong_line", (
            f"{line} has phone number {cf.line_phones[line]}, not the customer's number ({phones}). "
            "Look up the other line IDs in the customer record with get_details_by_id and use "
            "the one whose phone_number matches."))
    return Violation("wrong_line", (
        f"First confirm that {line} is the customer's line: call get_details_by_id on the line IDs "
        f"in the customer record and use the one whose phone_number is {phones}."))


def check_transfer(call, cf: CaseFile) -> Violation | None:
    if call.name != "transfer_to_human_agents":
        return None
    allowed, _ = cf.escalation_allowed()
    if allowed:
        return None
    remaining = "\n".join(f"- {STEPS[s][0]}" for s in cf.remaining())
    nxt = cf.next_step()
    if nxt == "data_usage" and cf.customer_id and cf.customer_line:
        remaining += (f"\nDo this now: get_data_usage(customer_id={cf.customer_id}, "
                      f"line_id={cf.customer_line}).")
    elif nxt == "line_status" and cf.customer_line:
        remaining += f"\nDo this now: get_details_by_id(id={cf.customer_line})."
    hint = f"These checks have not been done yet:\n{remaining}\n" if remaining else (
        "The issue type is not clear yet: ask the customer to describe the problem.\n")
    return Violation("early_transfer", (
        "Do not transfer yet. Policy: transfer only if the request cannot be handled with "
        "your actions, after trying everything. " + hint +
        "Continue with the next check by asking the customer to do it on their phone."))


def check_approval(call, cf: CaseFile) -> Violation | None:
    """Policy pre-checks for account-changing actions."""
    if call.name not in WRITE_ACTIONS:
        return None
    args = call.arguments or {}
    if call.name == "send_payment_request":
        bill = str(args.get("bill_id", ""))
        if bill not in cf.overdue_bills:
            return Violation("approval", (
                f"Approval denied: bill {bill} has not been confirmed as Overdue. "
                "Check the bill status first (get_bills_for_customer or get_details_by_id)."))
    if call.name == "refuel_data":
        try:
            gb = float(args.get("gb_amount", 0))
        except (TypeError, ValueError):
            gb = 0
        if not 0 < gb <= MAX_REFUEL_GB:
            return Violation("approval", (
                f"Approval denied: refuel amount must be more than 0 and at most {MAX_REFUEL_GB} GB."))
    if call.name == "resume_line":
        line = str(args.get("line_id", ""))
        if line in cf.suspended_lines_with_ended_contract:
            return Violation("approval", (
                f"Approval denied: line {line}'s contract has ended. Policy does not allow "
                "resuming it; transfer the customer to a human agent."))
    return None


def check_proposal(msg, cf: CaseFile, agent_tool_names: set[str]) -> list[Violation]:
    out: list[Violation] = []
    for call in getattr(msg, "tool_calls", None) or []:
        for check in (
            lambda c: check_unknown_tool(c, agent_tool_names),
            lambda c: check_identifiers(c, cf),
            lambda c: check_line(c, cf),
            lambda c: check_transfer(c, cf),
            lambda c: check_approval(c, cf),
        ):
            v = check(call)
            if v:
                out.append(v)
                break
    return out
