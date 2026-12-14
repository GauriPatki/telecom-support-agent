# Failure analysis log

Failure types seen in baseline conversations (built-in `llm_agent`,
Gemini 3.1 Flash-Lite agent, Gemini 3.5 Flash customer simulator). Each type
lists the evidence and the agent change meant to fix it. Counts get filled in
from the `small` and `train` baseline runs.

| # | Failure type | Evidence | Planned fix (Phase 2) | Count |
|---|---|---|---|---|
| F1 | **Calls the customer's device tools itself.** Treats on-phone checks (`check_network_status`, `run_speed_test`, `check_vpn_status`, ...) as its own tools and gets "Tool not found". | first_try, both tasks: 11 calls to nonexistent tools | Tool-call validator: only the agent's own tools can be called; a device-side check becomes a one-step instruction to the customer | 10 of 10 baseline failures |
| F2 | **Reads "tool not found" as a system outage and escalates.** Transfer summaries say the tools are "unavailable or malfunctioning". | first_try, both tasks | Escalation gate: transfer only when the policy allows it, never because of the agent's own invalid calls | 9 of 10 (the 10th ended on too many tool errors) |
| F3 | **Transfers to a human when the task was solvable.** | first_try: 2 of 2 transfers were not expected | Escalation gate + diagnostic checklist must be exhausted first | baseline_small: 9 of 18 conversations that needed no transfer |
| F4 | **Invents customer identifiers.** First tool call uses a made-up phone number before the customer has given one. | first_try, both tasks (202-555-0186, 123-456-7890) | Argument guard: identifiers must appear in the conversation or an earlier tool result | 9 of 10 (incl. literal placeholders such as "unknown") |
| F5 | **Misses evidence it already retrieved.** Line record showed `roaming_enabled: false` and the customer was abroad; agent never connected it to the data problem. | first_try, roaming_disabled_on | Diagnostic checklist per issue type (mobile data: abroad? account roaming? device roaming? data limit? data saver? VPN? network mode?) | data_mode_off: status bar showed "Data Disabled" after reboot, never acted on |
| F6 | **Never asks the key question.** Didn't ask whether the customer is travelling, so the roaming fix was never considered. | first_try, both tasks | Same checklist; "are you abroad?" is an early step for mobile data issues | |
| F7 | **Gives several instructions at once.** Customer simulator pushed back: "one action at a time". | first_try, roaming_disabled_on | Response guard: at most one customer action per message | 2 (customer complained in data_mode_off, break_app_storage_permission) |
| F8 | **Looks up the wrong line first.** Checked L1001 before the line the customer named. | first_try, both tasks | Line selection from the number the customer gave | 8 of 10; in data_usage_exceeded it caused the failure (checked usage on the wrong line, so missed that the data limit was exceeded) |
| F9 | **Fixes roaming on the account but not on the phone.** Customer abroad said the phone showed "Data Roaming: No"; agent re-enabled account roaming (already on) and never asked for toggle_roaming. | agent_v1_small, roaming_enabled_off | Case notes: when abroad, both account roaming and phone Data Roaming; flag when the customer reports phone roaming off | 1 of 3 v1 failures |
| F10 | **Transfer rule counted a step as done when it was only mentioned.** "Roaming" counted as checked because the customer read out "Data Roaming Enabled: Yes", though nobody asked if they were abroad. | agent_v1_small, all 3 failures | Roaming step needs the abroad question; customer's line must be confirmed before line checks | 3 of 3 v1 failures |

## Version 1 (agent_v1_small): 85% pass^1, 3 failures

All 3 failures were mobile data. Two were wrong-line checks (F8: L1001 instead of the customer's
L1002, so a roaming-off line and an exceeded data limit were missed); one was F9. Version 2 adds a
`wrong_line` guard (line actions must target the line whose number the customer gave), tighter
roaming coverage (F10), abroad / phone-roaming flags in the case notes, and rewrites a guessed
phone-number lookup into a question without spending a retry.

## Baseline numbers (baseline_small, 20 tasks, 1 trial)

pass^1 50% (95% CI 30-70%). MMS 1/6, mobile data 5/8, service 4/6. Transfers in 11 of 20
conversations: both expected transfers made, plus 9 unnecessary ones. Action recall 52.5%.
One conversation ended with too many tool errors.

Failure counts above come from the 10 failed baseline conversations (failures.txt).

Customer-simulator errors (not counted against the agent): in break_app_storage_permission the
customer checked permissions for an app called "messaging app" instead of "messaging"; the agent's
instruction did not name the app exactly, so this is counted as shared.
