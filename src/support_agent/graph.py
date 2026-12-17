"""The agent's decision loop as a LangGraph graph.

One graph run produces the agent's next action for one turn:

    decide ──> check ──ok─────────────────────────> END
      ^          ├──phone action called as a tool──> rewrite ──> END
      └─retry────┤ (other rule broken, retries left: model sees the reason)
                 └─out of retries──> fallback ──> END

`decide` is the only node that calls the LLM. `check` runs the guards in
guards.py on the proposed action. The most common mistake, calling one of the
customer's phone actions as if it were the agent's own tool, already says what
the agent wants, so `rewrite` turns it into an instruction to the customer
with no extra LLM call. For other broken rules the feedback is shown to the
model on the next `decide`. `fallback` turns a still-invalid action into a
safe one.

The graph does not execute tools: tau2 (in evaluation) or the MCP server (in
the live app) does that, and the result comes back as the next turn's input.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from tau2.data_model.message import AssistantMessage, SystemMessage
from tau2.utils.llm_utils import generate

from support_agent.case_file import DEVICE_ACTIONS, STEP_QUESTIONS, build_case_file
from support_agent.guards import check_proposal
from support_agent.prompts import case_notes, feedback_note, system_prompt


@dataclass(frozen=True)
class AgentConfig:
    """Switches for ablations; each registered agent name fixes one combination."""

    use_case_notes: bool = True
    use_guards: bool = True
    max_retries: int = 2            # extra LLM calls allowed per turn when a guard fires
    # After this many blocked transfers in a conversation, a transfer goes through (a safety
    # valve so the agent can never loop). Large enough to walk a whole layered checklist.
    max_blocked_transfers: int = 12
    rewrite_device_calls: bool = True  # phone action as tool call -> customer instruction, no retry


class TurnState(TypedDict, total=False):
    history: list            # tau2 messages so far, including this turn's input
    blocked_transfers: int   # carried across turns
    proposal: Any            # AssistantMessage proposed by the model
    feedback: list[str]
    attempts: int
    cost: float
    events: list[dict]       # what the guards did this turn (saved with the message)
    codes: list[str]         # codes of the rules the current proposal breaks
    next_step: str           # next unchecked troubleshooting step, when a transfer is blocked


def build_graph(llm: str, llm_args: dict, tools: list, policy: str, config: AgentConfig):
    tool_names = {t.name for t in tools}
    base_prompt = system_prompt(policy, sorted(tool_names))

    def decide(state: TurnState) -> TurnState:
        history = state["history"]
        prompt = base_prompt
        if config.use_case_notes:
            prompt += "\n" + case_notes(build_case_file(history))
        if state.get("feedback"):
            prompt += "\n" + feedback_note(state["feedback"])
        msg = generate(model=llm, tools=tools,
                       messages=[SystemMessage(role="system", content=prompt), *history],
                       call_name="support_agent_decide", **llm_args)
        events = list(state.get("events", []))
        # Deterministic repairs (no extra LLM call): the policy allows one tool
        # call per turn and no text alongside a tool call.
        if msg.tool_calls and len(msg.tool_calls) > 1:
            events.append({"type": "repair", "code": "multiple_tool_calls",
                           "dropped": [c.name for c in msg.tool_calls[1:]]})
            msg.tool_calls = msg.tool_calls[:1]
        if msg.tool_calls and msg.content:
            msg.content = None
        return {"proposal": msg, "attempts": state.get("attempts", 0) + 1,
                "cost": state.get("cost", 0.0) + (msg.cost or 0.0), "events": events}

    def check(state: TurnState) -> TurnState:
        if not config.use_guards:
            return {"feedback": []}
        cf = build_case_file(state["history"])
        violations = check_proposal(state["proposal"], cf, tool_names)
        blocked = state.get("blocked_transfers", 0)
        events = list(state.get("events", []))
        kept = []
        for v in violations:
            if v.code == "early_transfer":
                if blocked >= config.max_blocked_transfers:
                    events.append({"type": "allowed", "code": v.code,
                                   "reason": "block limit reached"})
                    continue
                blocked += 1
            kept.append(v)
            call = state["proposal"].tool_calls[0]
            events.append({"type": "blocked", "code": v.code, "tool": call.name,
                           "args": dict(call.arguments or {})})
        return {"feedback": [v.feedback for v in kept], "blocked_transfers": blocked,
                "events": events, "codes": [v.code for v in kept],
                "next_step": cf.next_step() or ""}

    def route(state: TurnState) -> str:
        if not state.get("feedback"):
            return "done"
        call = state["proposal"].tool_calls[0]
        if config.rewrite_device_calls and state.get("codes") == ["unknown_tool"] \
                and call.name in DEVICE_ACTIONS:
            return "rewrite"
        if config.rewrite_device_calls and state.get("codes") == ["made_up_id"] \
                and call.name == "get_customer_by_phone":
            return "rewrite"
        # A blocked transfer whose next step is a question for the customer: ask it
        # directly. In validation the model kept re-proposing the transfer instead.
        if config.rewrite_device_calls and state.get("codes") == ["early_transfer"] \
                and state.get("next_step") in STEP_QUESTIONS:
            return "rewrite"
        return "retry" if state["attempts"] <= config.max_retries else "fallback"

    def rewrite(state: TurnState) -> TurnState:
        msg: AssistantMessage = state["proposal"]
        call = msg.tool_calls[0]
        events = list(state.get("events", []))
        if call.name == "get_customer_by_phone":
            events.append({"type": "rewrite", "code": "ask_for_phone_number", "tool": call.name})
            return {"proposal": _reply(msg, ASK_PHONE), "events": events}
        if call.name == "transfer_to_human_agents":
            step = state["next_step"]
            events.append({"type": "rewrite", "code": "transfer_to_next_step", "tool": call.name,
                           "step": step})
            return {"proposal": _reply(msg, STEP_QUESTIONS[step]), "events": events}
        events.append({"type": "rewrite", "code": "device_action_to_customer", "tool": call.name})
        return {"proposal": _ask_customer(msg, call), "events": events}

    def fallback(state: TurnState) -> TurnState:
        msg: AssistantMessage = state["proposal"]
        call = msg.tool_calls[0] if msg.tool_calls else None
        events = list(state.get("events", []))
        if call and call.name in DEVICE_ACTIONS:
            msg = _ask_customer(msg, call)
            events.append({"type": "fallback", "code": "device_action_as_question",
                           "tool": call.name})
        elif call and "made_up_id" in state.get("codes", []):
            msg = _reply(msg, ASK_PHONE)
            events.append({"type": "fallback", "code": "ask_for_identifier", "tool": call.name})
        else:
            events.append({"type": "fallback", "code": "kept_last_proposal",
                           "tool": call.name if call else None})
        return {"proposal": msg, "events": events}

    g = StateGraph(TurnState)
    g.add_node("decide", decide)
    g.add_node("check", check)
    g.add_node("fallback", fallback)
    g.add_node("rewrite", rewrite)
    g.add_edge(START, "decide")
    g.add_edge("decide", "check")
    g.add_conditional_edges("check", route, {"done": END, "retry": "decide",
                                             "rewrite": "rewrite", "fallback": "fallback"})
    g.add_edge("rewrite", END)
    g.add_edge("fallback", END)
    return g.compile()


ASK_PHONE = ("I'd be glad to help. To look up your account, could you please tell me the phone "
             "number of the line you're having trouble with?")
# Account identifiers mean nothing on the phone itself, so they are left out of
# instructions to the customer.
_ACCOUNT_ARGS = {"customer_id", "line_id", "phone_number", "bill_id", "id"}


def _reply(msg: AssistantMessage, text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=text, cost=msg.cost, usage=msg.usage,
                            raw_data=msg.raw_data)


def _ask_customer(msg: AssistantMessage, call) -> AssistantMessage:
    """Turn a phone-action tool call into a one-step instruction to the customer."""
    action = call.name.replace("_", " ")
    args = ", ".join(f"{k} = {v}" for k, v in (call.arguments or {}).items()
                     if k not in _ACCOUNT_ARGS)
    detail = f" ({args})" if args else ""
    return _reply(msg, f"Could you please do this on your phone: {action}{detail}? "
                       "Let me know what it shows.")


def run_turn(graph, history: list, blocked_transfers: int) -> tuple[AssistantMessage, int]:
    out = graph.invoke({"history": history, "blocked_transfers": blocked_transfers,
                        "attempts": 0, "cost": 0.0, "events": [], "feedback": [],
                        "codes": []})
    msg: AssistantMessage = out["proposal"]
    msg.cost = out.get("cost") or msg.cost
    raw: Optional[dict] = msg.raw_data if isinstance(msg.raw_data, dict) else {}
    msg.raw_data = {**raw, "support_agent": {"llm_calls": out["attempts"],
                                             "events": out.get("events", [])}}
    return msg, out.get("blocked_transfers", blocked_transfers)
