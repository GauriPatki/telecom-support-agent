"""System prompt and the per-turn case notes."""

from __future__ import annotations

from support_agent.case_file import DEVICE_ACTIONS, STEPS, CaseFile

AGENT_INSTRUCTIONS = """\
You are a telecom technical-support agent. You help the customer according to the <policy> below.

How this conversation works:
- In each turn you either send ONE message to the customer or make ONE tool call. Never both.
- Your tools act on the company's systems (customer records, lines, bills, roaming, data refuel,
  payment requests, transfers). Your tools are exactly: {agent_tools}.
- Everything on the customer's PHONE is done by the customer, not by you: {device_actions}.
  To use one, ask the customer to do it and wait for their answer.
- Give the customer exactly ONE action per message, then wait for the result.
- Never guess identifiers (phone numbers, IDs). Ask the customer, or use ones you have looked up.
- Work through the troubleshooting steps for the customer's issue one by one. After each fix,
  ask the customer to re-test (status bar, speed test, or sending an MMS) before moving on.
  A mobile-data issue is solved only when the speed test shows "excellent".
- Transfer to a human ONLY when the policy says so (e.g. SIM locked by PIN/PUK, a suspension you
  are not allowed to lift) or after every troubleshooting step for the issue has been tried.
  A tool error caused by your own mistake is never a reason to transfer.
"""

SYSTEM_PROMPT = """\
<instructions>
{instructions}
</instructions>
<policy>
{policy}
</policy>"""

CASE_NOTES = """\
<case_notes>
These notes are generated from the conversation so far.
Issue type: {issue}
Troubleshooting steps already raised: {covered}
Steps still to do (in this order): {remaining}
{flags}</case_notes>"""


def system_prompt(policy: str, agent_tools: list[str]) -> str:
    instructions = AGENT_INSTRUCTIONS.format(
        agent_tools=", ".join(sorted(agent_tools)),
        device_actions=", ".join(sorted(DEVICE_ACTIONS)),
    )
    return SYSTEM_PROMPT.format(instructions=instructions, policy=policy)


def case_notes(cf: CaseFile) -> str:
    if not cf.issue_type:
        return CASE_NOTES.format(issue="not identified yet: ask the customer what is wrong",
                                 covered="none", remaining="identify the customer and the issue",
                                 flags="")
    remaining = cf.remaining()
    flags = []
    allowed, why = cf.escalation_allowed()
    if allowed and (cf.sim_locked or cf.unliftable_suspension):
        flags.append(f"Escalation is required: {why}.")
    if cf.customer_line:
        flags.append(f"The customer's line is {cf.customer_line}: use this line_id for every line check.")
    elif cf.customer_phones:
        flags.append("Find the customer's line: get_details_by_id on the line IDs in the customer record, "
                     "and use the one whose phone_number matches the number the customer gave.")
    if cf.abroad:
        flags.append("The customer is ABROAD: their line must have roaming enabled (check roaming_enabled; "
                     "enable_roaming if false) AND Data Roaming must be ON on the phone (toggle_roaming if off).")
    if cf.phone_roaming_off and cf.abroad:
        flags.append("The customer reported Data Roaming is OFF on the phone: ask them to turn it on (toggle_roaming).")
    if cf.data_exceeded:
        used, allowance = cf.data_exceeded
        flags.append(f"DATA LIMIT EXCEEDED on {cf.customer_line}: {used:g} GB used of {allowance:g} GB. "
                     "Mobile data (and MMS) will not work until this is fixed: offer a data refuel "
                     "(max 2 GB, confirm the price first) or a plan change.")
    if cf.overdue_bills:
        flags.append(f"Overdue bills found: {', '.join(sorted(cf.overdue_bills))}.")
    return CASE_NOTES.format(
        issue=cf.issue_type.replace("_", " "),
        covered=", ".join(sorted(cf.covered & set(STEPS))) or "none",
        remaining="; ".join(STEPS[s][0] for s in remaining) or "none (all covered)",
        flags="".join(f"{f}\n" for f in flags),
    )


def feedback_note(feedback: list[str]) -> str:
    joined = "\n".join(f"- {f}" for f in feedback)
    return ("<correction>\nYour previous proposed action was rejected and NOT executed:\n"
            f"{joined}\nChoose a different next action.\n</correction>")
