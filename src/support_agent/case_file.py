"""Facts the agent has established so far, read from the conversation.

Everything here is plain, deterministic code over the message history. It
costs no LLM calls, which matters on a free tier with a daily request cap,
and it makes each guard decision explainable in a trace.

The checklists follow the tau2 telecom tech-support manual: for each issue
type, the causes the agent must rule out before it may hand the customer to a
human.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

# The policy states "The current time is 2025-02-25 12:08:00 EST."
POLICY_TODAY = date(2025, 2, 25)

# Actions that exist only on the customer's phone. The agent must ask the
# customer to perform them; it cannot call them itself.
DEVICE_ACTIONS = {
    "check_status_bar", "check_network_status", "check_network_mode_preference",
    "check_sim_status", "check_data_restriction_status", "check_apn_settings",
    "check_wifi_status", "check_wifi_calling_status", "check_vpn_status",
    "check_installed_apps", "check_app_status", "check_app_permissions",
    "run_speed_test", "can_send_mms", "set_network_mode_preference",
    "toggle_airplane_mode", "reseat_sim_card", "toggle_data", "toggle_roaming",
    "toggle_data_saver_mode", "set_apn_settings", "reset_apn_settings",
    "toggle_wifi", "toggle_wifi_calling", "connect_vpn", "disconnect_vpn",
    "grant_app_permission", "reboot_device", "check_payment_request", "make_payment",
}

ISSUE_MMS, ISSUE_DATA, ISSUE_SERVICE = "mms_issue", "mobile_data_issue", "service_issue"

# Checklist step -> (description shown to the model, regex that shows the step
# was raised by the agent or reported by the customer).
STEPS: dict[str, tuple[str, str]] = {
    "airplane": ("Airplane Mode is off (status bar or network status)", r"airplane"),
    "sim": ("SIM card status (missing -> reseat; locked by PIN/PUK -> escalate)", r"\bsim\b"),
    "apn": ("APN settings / MMSC URL (incorrect -> reset_apn_settings, then reboot_device)",
            r"\bapn\b|mmsc"),
    "line_status": ("Line status on the account (suspended? overdue bill? contract end date?)",
                    None),  # checked from agent tool results
    "mobile_data_switch": ("Mobile data switch is ON (check_network_status, toggle_data)",
                           r"network status|mobile data (is )?(switch|setting|toggle|enabled|disabled|on\b|off\b)"
                           r"|toggle_data\b|turn(ed)? (on|off) (your )?mobile data|data (enabled|disabled)"),
    "roaming": ("Ask whether the customer is abroad. If so: roaming enabled on their line "
                "(enable_roaming) AND Data Roaming ON on the phone (toggle_roaming)",
                r"abroad|travel|overseas|out of the country|outside (of )?(the|your) (country|home)"),
    "data_usage": ("Data used vs plan limit (get_data_usage + plan); over limit -> refuel (max 2GB) or change plan",
                   None),  # checked from agent tool results
    "data_saver": ("Data Saver mode (check_data_restriction_status)", r"data saver|data restriction"),
    "vpn": ("VPN (check_vpn_status; connected with poor performance -> disconnect_vpn)", r"\bvpn\b"),
    "network_mode": ("Network mode preference (2G/3G -> set to 4g_5g_preferred)",
                     r"network mode|network preference|mode preference|\b2g\b|\b3g\b|4g_5g"),
    "speed_test": ("Speed test result is 'excellent' (run_speed_test)", r"speed test|run_speed_test"),
    "can_send_mms": ("Can the phone send MMS (can_send_mms)", r"can_send_mms|send (an? )?(mms|picture|photo)"),
    "wifi_calling": ("Wi-Fi Calling is OFF (check_wifi_calling_status, toggle_wifi_calling)",
                     r"wi-?fi calling"),
    "app_permissions": ("Messaging app has 'storage' AND 'sms' permissions "
                        "(check_app_permissions(app_name='messaging'), grant_app_permission)",
                        r"permission"),
}

CHECKLISTS: dict[str, list[str]] = {
    ISSUE_SERVICE: ["airplane", "sim", "line_status", "apn"],
    ISSUE_DATA: ["airplane", "mobile_data_switch", "roaming", "data_usage", "data_saver",
                 "vpn", "network_mode", "speed_test"],
    ISSUE_MMS: ["can_send_mms", "airplane", "mobile_data_switch", "network_mode", "apn",
                "wifi_calling", "app_permissions"],
}

_MMS_RE = re.compile(r"\bmms\b|picture message|photo|pictures?\b|multimedia|\bimages?\b|video message", re.I)
_NO_SERVICE_RE = re.compile(r"no service|no signal|no bars|can'?t (make|place|receive) calls?|cannot (make|place) calls?"
                            r"|emergency (calls )?only|\bsos\b", re.I)
_DATA_RE = re.compile(r"mobile data|\bdata\b|internet|slow|speed|brows|web ?pages?", re.I)
_SERVICE_RE = re.compile(r"signal|calls?\b|network|\bsim\b|service", re.I)
_LOCKED_RE = re.compile(r"\b(pin|puk)\b", re.I)
_ABROAD_RE = re.compile(r"\b(abroad|overseas|travel(l)?ing|out of the country|on (a )?(trip|vacation))\b", re.I)
_NOT_ABROAD_RE = re.compile(r"\b(not|n't) (abroad|travel|traveling|travelling)|\bat home\b|in the (us|u\.s\.?|united states)",
                            re.I)
_PHONE_ROAMING_OFF_RE = re.compile(r"data roaming[^.,;\n]{0,25}?\b(disabled|off|no)\b", re.I)
_PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}")


@dataclass
class CaseFile:
    issue_type: str | None = None
    covered: set[str] = field(default_factory=set)
    sim_locked: bool = False
    unliftable_suspension: bool = False
    suspended_lines_with_ended_contract: set[str] = field(default_factory=set)
    overdue_bills: set[str] = field(default_factory=set)
    known_text: str = ""  # customer messages + tool results, for identifier checks
    customer_phones: set[str] = field(default_factory=set)   # 10-digit numbers the customer gave
    line_phones: dict[str, str] = field(default_factory=dict)  # line_id -> 10-digit phone (looked up)
    customer_line: str | None = None   # the looked-up line whose number the customer gave
    abroad: bool | None = None         # True / False once the customer has said, else None
    phone_roaming_off: bool = False    # customer reported Data Roaming off on the phone

    def remaining(self) -> list[str]:
        if not self.issue_type:
            return []
        return [s for s in CHECKLISTS[self.issue_type] if s not in self.covered]

    def escalation_allowed(self) -> tuple[bool, str]:
        if self.sim_locked:
            return True, "SIM is locked by PIN/PUK (policy: escalate)"
        if self.unliftable_suspension:
            return True, "line suspended and contract has ended (policy: cannot resume)"
        if self.issue_type and not self.remaining():
            return True, "all troubleshooting steps for this issue have been covered"
        return False, ""


def _role(msg) -> str:
    r = getattr(msg, "role", "")
    return getattr(r, "value", r)


def _iter_tool_messages(msg):
    if hasattr(msg, "tool_messages"):
        yield from msg.tool_messages
    elif _role(msg) == "tool":
        yield msg


def build_case_file(messages) -> CaseFile:
    cf = CaseFile()
    customer_texts, agent_texts, tool_results, agent_calls = [], [], [], []
    for m in messages:
        role = _role(m)
        if role == "user" and getattr(m, "content", None):
            customer_texts.append(m.content)
        elif role == "assistant":
            if getattr(m, "content", None):
                agent_texts.append(m.content)
            agent_calls.extend(getattr(m, "tool_calls", None) or [])
        else:
            for tm in _iter_tool_messages(m):
                if getattr(tm, "content", None):
                    tool_results.append(tm.content)

    cf.issue_type = classify_issue(" ".join(customer_texts))

    talk = "\n".join(agent_texts + customer_texts)
    for step, (_, pattern) in STEPS.items():
        if pattern and re.search(pattern, talk, re.I):
            cf.covered.add(step)
    results = "\n".join(tool_results)
    if '"line_id"' in results and '"status"' in results:
        cf.covered.add("line_status")
    if "data_used_gb" in results and ("data_limit_gb" in results
                                      or any(c.name == "get_data_usage" for c in agent_calls)):
        cf.covered.add("data_usage")

    cf.sim_locked = any(_LOCKED_RE.search(t) and re.search(r"lock", t, re.I) for t in customer_texts)
    cf.suspended_lines_with_ended_contract = _ended_suspended_lines(tool_results)
    cf.unliftable_suspension = bool(cf.suspended_lines_with_ended_contract)
    cf.overdue_bills = _overdue_bills(tool_results)
    cf.known_text = "\n".join(customer_texts + tool_results)

    cf.customer_phones = {_last10(m) for t in customer_texts for m in _PHONE_RE.findall(t)}
    cf.line_phones = _line_phones(tool_results)
    matches = [lid for lid, ph in cf.line_phones.items() if ph in cf.customer_phones]
    cf.customer_line = matches[0] if len(matches) == 1 else None

    said = " ".join(customer_texts)
    if _NOT_ABROAD_RE.search(said):
        cf.abroad = False
    elif _ABROAD_RE.search(said):
        cf.abroad = True
    cf.phone_roaming_off = bool(_PHONE_ROAMING_OFF_RE.search(said))
    return cf


def _last10(phone: str) -> str:
    return re.sub(r"\D", "", phone)[-10:]


def _line_phones(results: list[str]) -> dict[str, str]:
    out = {}
    for rec in _records(results, "line_id"):
        lid = re.match(r'"line_id"\s*:\s*"([^"]+)"', rec)
        ph = re.search(r'"phone_number"\s*:\s*"([^"]+)"', rec)
        if lid and ph:
            out[lid.group(1)] = _last10(ph.group(1))
    return out


def classify_issue(customer_text: str) -> str | None:
    if _MMS_RE.search(customer_text):
        return ISSUE_MMS
    if _NO_SERVICE_RE.search(customer_text):
        return ISSUE_SERVICE
    if _DATA_RE.search(customer_text):
        return ISSUE_DATA
    if _SERVICE_RE.search(customer_text):
        return ISSUE_SERVICE
    return None


def _records(results: list[str], key: str) -> list[str]:
    """Split tool-result text into chunks that each start at a `"key"` field."""
    chunks = []
    for text in results:
        parts = re.split(rf'(?="{key}"\s*:)', text)
        chunks.extend(p for p in parts if p.startswith(f'"{key}"'))
    return chunks


def _ended_suspended_lines(results: list[str]) -> set[str]:
    out = set()
    for rec in _records(results, "line_id"):
        lid = re.match(r'"line_id"\s*:\s*"([^"]+)"', rec)
        status = re.search(r'"status"\s*:\s*"([^"]+)"', rec)
        end = re.search(r'"contract_end_date"\s*:\s*"(\d{4}-\d{2}-\d{2})', rec)
        if lid and status and end and status.group(1).lower() == "suspended":
            if date.fromisoformat(end.group(1)) < POLICY_TODAY:
                out.add(lid.group(1))
    return out


def _overdue_bills(results: list[str]) -> set[str]:
    out = set()
    for rec in _records(results, "bill_id"):
        bid = re.match(r'"bill_id"\s*:\s*"([^"]+)"', rec)
        status = re.search(r'"status"\s*:\s*"([^"]+)"', rec)
        if bid and status and status.group(1).lower() == "overdue":
            out.add(bid.group(1))
    return out
