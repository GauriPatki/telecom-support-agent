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

# The manual treats the issues as layers: MMS needs working mobile data, which needs
# working service. A customer who complains about MMS can have problems in every layer
# (validation finding: 4 of 5 MMS failures missed an exceeded data limit), so each
# checklist includes the layers beneath it.
_SERVICE_STEPS = ["airplane", "sim", "line_status"]
_DATA_STEPS = ["mobile_data_switch", "roaming", "data_usage", "data_saver", "vpn", "network_mode"]
CHECKLISTS: dict[str, list[str]] = {
    ISSUE_SERVICE: _SERVICE_STEPS + ["apn"],
    ISSUE_DATA: _SERVICE_STEPS + _DATA_STEPS + ["speed_test"],
    ISSUE_MMS: ["can_send_mms"] + _SERVICE_STEPS + _DATA_STEPS + ["apn", "wifi_calling",
                                                                   "app_permissions"],
}

# Steps the agent does with its own tools; every other step is asked of the customer.
AGENT_STEPS = {"line_status", "data_usage"}

# What to ask the customer when a transfer is blocked and this step is next. The
# wording names the phone action so the customer knows exactly what to do.
STEP_QUESTIONS = {
    "airplane": "Before we go further: could you check your status bar and tell me whether "
                "Airplane Mode is on?",
    "sim": "Could you please check your SIM card status on your phone (check sim status) and "
           "tell me what it shows?",
    "mobile_data_switch": "Could you please check your network status on your phone and tell me "
                          "whether Mobile Data is enabled?",
    "roaming": "Are you currently travelling abroad, outside your home country?",
    "data_saver": "Could you please check whether Data Saver mode is on (check data restriction "
                  "status)?",
    "vpn": "Could you please check whether a VPN is connected on your phone (check vpn status)?",
    "network_mode": "Could you please check your network mode preference on your phone and tell "
                    "me what it is set to?",
    "speed_test": "Could you please run a speed test on your phone and tell me the result?",
    "can_send_mms": "Could you please try sending an MMS (can send mms) and tell me the result?",
    "apn": "Could you please check your APN settings on your phone and tell me the APN name and "
           "MMSC URL?",
    "wifi_calling": "Could you please check whether Wi-Fi Calling is on (check wifi calling "
                    "status)?",
    "app_permissions": "Could you please check the permissions of your messaging app (check app "
                       "permissions, app_name = messaging) and tell me which ones it has?",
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
    customer_id: str | None = None     # from the customer record
    data_exceeded: tuple[float, float] | None = None  # (used, allowance) on the customer's line

    def next_step(self) -> str | None:
        rem = self.remaining()
        return rem[0] if rem else None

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

    cid = re.search(r'"customer_id"\s*:\s*"([^"]+)"', results)
    cf.customer_id = cid.group(1) if cid else None
    cf.data_exceeded = _data_exceeded(tool_results, cf.customer_line)
    return cf


def _num(rec: str, key: str) -> float | None:
    m = re.search(rf'"{key}"\s*:\s*"?([\d.]+)', rec)
    return float(m.group(1)) if m else None


def _data_exceeded(results: list[str], line: str | None) -> tuple[float, float] | None:
    """(used, allowance) if the customer's line has used more than its plan allows."""
    if not line:
        return None
    used = refuel = limit = None
    plan_id = None
    for rec in _records(results, "line_id"):
        if re.match(rf'"line_id"\s*:\s*"{re.escape(line)}"', rec):
            used = _num(rec, "data_used_gb") if _num(rec, "data_used_gb") is not None else used
            refuel = _num(rec, "data_refueling_gb") if _num(rec, "data_refueling_gb") is not None else refuel
            limit = _num(rec, "data_limit_gb") if _num(rec, "data_limit_gb") is not None else limit
            pm = re.search(r'"plan_id"\s*:\s*"([^"]+)"', rec)
            plan_id = pm.group(1) if pm else plan_id
    if limit is None and plan_id:
        for rec in _records(results, "plan_id"):
            if re.match(rf'"plan_id"\s*:\s*"{re.escape(plan_id)}"', rec) and "data_limit_gb" in rec:
                limit = _num(rec, "data_limit_gb")
    if used is None or limit is None:
        return None
    allowance = limit + (refuel or 0.0)
    return (used, allowance) if used > allowance else None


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
