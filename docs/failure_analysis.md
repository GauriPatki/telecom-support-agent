# Failure analysis log

Failure types seen in baseline conversations (built-in `llm_agent`,
Gemini 3.1 Flash-Lite agent, Gemini 3.5 Flash customer simulator). Each type
lists the evidence and the agent change meant to fix it. Counts get filled in
from the `small` and `train` baseline runs.

| # | Failure type | Evidence | Planned fix (Phase 2) | Count |
|---|---|---|---|---|
| F1 | **Calls the customer's device tools itself.** Treats on-phone checks (`check_network_status`, `run_speed_test`, `check_vpn_status`, ...) as its own tools and gets "Tool not found". | first_try, both tasks: 11 calls to nonexistent tools | Tool-call validator: only the agent's own tools can be called; a device-side check becomes a one-step instruction to the customer | |
| F2 | **Reads "tool not found" as a system outage and escalates.** Transfer summaries say the tools are "unavailable or malfunctioning". | first_try, both tasks | Escalation gate: transfer only when the policy allows it, never because of the agent's own invalid calls | |
| F3 | **Transfers to a human when the task was solvable.** | first_try: 2 of 2 transfers were not expected | Escalation gate + diagnostic checklist must be exhausted first | baseline_small: 9 of 18 conversations that needed no transfer |
| F4 | **Invents customer identifiers.** First tool call uses a made-up phone number before the customer has given one. | first_try, both tasks (202-555-0186, 123-456-7890) | Argument guard: identifiers must appear in the conversation or an earlier tool result | |
| F5 | **Misses evidence it already retrieved.** Line record showed `roaming_enabled: false` and the customer was abroad; agent never connected it to the data problem. | first_try, roaming_disabled_on | Diagnostic checklist per issue type (mobile data: abroad? account roaming? device roaming? data limit? data saver? VPN? network mode?) | |
| F6 | **Never asks the key question.** Didn't ask whether the customer is travelling, so the roaming fix was never considered. | first_try, both tasks | Same checklist; "are you abroad?" is an early step for mobile data issues | |
| F7 | **Gives several instructions at once.** Customer simulator pushed back: "one action at a time". | first_try, roaming_disabled_on | Response guard: at most one customer action per message | |
| F8 | **Looks up the wrong line first.** Checked L1001 before the line the customer named. | first_try, both tasks | Line selection from the number the customer gave | |

## Baseline numbers (baseline_small, 20 tasks, 1 trial)

pass^1 50% (95% CI 30-70%). MMS 1/6, mobile data 5/8, service 4/6. Transfers in 11 of 20
conversations: both expected transfers made, plus 9 unnecessary ones. Action recall 52.5%.
One conversation ended with too many tool errors.

Customer-simulator errors (not counted against the agent): none seen yet.
