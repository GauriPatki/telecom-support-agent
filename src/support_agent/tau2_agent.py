"""Plugs the LangGraph agent into tau2 as a half-duplex agent.

Registered names (pick one with `run_eval.py --agent <name>`):

  support_agent              case notes + guards (the full agent)
  support_agent_notes_only   case notes, no guards        (ablation)
  support_agent_guards_only  guards, no case notes        (ablation)

The built-in `llm_agent` is the baseline all of these are compared with.
"""

from __future__ import annotations

from typing import Optional

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import AssistantMessage, Message, MultiToolMessage

from support_agent.graph import AgentConfig, build_graph, run_turn

VARIANTS: dict[str, AgentConfig] = {
    "support_agent": AgentConfig(),
    "support_agent_notes_only": AgentConfig(use_guards=False),
    "support_agent_guards_only": AgentConfig(use_case_notes=False),
}


class SupportAgentState:
    def __init__(self, messages: list):
        self.messages = messages
        self.blocked_transfers = 0


class SupportAgent(HalfDuplexAgent[SupportAgentState]):
    def __init__(self, tools, domain_policy: str, llm: str, llm_args: Optional[dict],
                 config: AgentConfig):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.llm = llm
        self.llm_args = dict(llm_args or {})
        self.config = config
        self.graph = build_graph(llm, self.llm_args, tools, domain_policy, config)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> SupportAgentState:
        return SupportAgentState(list(message_history) if message_history else [])

    def generate_next_message(self, message: ValidAgentInputMessage,
                              state: SupportAgentState) -> tuple[AssistantMessage, SupportAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        reply, state.blocked_transfers = run_turn(self.graph, state.messages,
                                                  state.blocked_transfers)
        state.messages.append(reply)
        return reply, state


def _factory(name: str):
    def create(tools, domain_policy, **kwargs):
        return SupportAgent(tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"),
                            llm_args=kwargs.get("llm_args"), config=VARIANTS[name])
    return create


def register() -> None:
    from tau2.registry import registry

    for name in VARIANTS:
        try:
            registry.register_agent_factory(_factory(name), name)
        except ValueError:
            pass  # already registered in this process
