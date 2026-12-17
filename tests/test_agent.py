"""Offline tests for the case file, the guards and the LangGraph loop (no API calls)."""

import pytest
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.environment.tool import as_tool

from support_agent import graph as G
from support_agent.case_file import ISSUE_DATA, ISSUE_MMS, ISSUE_SERVICE, build_case_file, classify_issue
from support_agent.guards import check_proposal

LINE_SUSPENDED_ENDED = ('{"line_id": "L1003", "phone_number": "555-123-2003", "status": "Suspended", '
                        '"contract_end_date": "2024-12-31", "roaming_enabled": false}')
BILLS = ('[{"bill_id": "B1001", "customer_id": "C1001", "status": "Paid"}, '
         '{"bill_id": "B1002", "customer_id": "C1001", "status": "Overdue"}]')


def user(text):
    return UserMessage(role="user", content=text)


def agent(text=None, call=None, **args):
    calls = [ToolCall(id="c1", name=call, arguments=args, requestor="assistant")] if call else None
    return AssistantMessage(role="assistant", content=text, tool_calls=calls)


def result(text):
    return ToolMessage(id="c1", role="tool", content=text, requestor="assistant")


# --- tools the agent really has (names only matter) ---------------------------------

def get_customer_by_phone(phone_number: str) -> str:
    """Look up a customer.

    Args:
        phone_number: Phone number.
    """
    return ""


def transfer_to_human_agents(summary: str) -> str:
    """Transfer.

    Args:
        summary: Summary.
    """
    return ""


def send_payment_request(customer_id: str, bill_id: str) -> str:
    """Send a payment request.

    Args:
        customer_id: Customer.
        bill_id: Bill.
    """
    return ""


TOOLS = [as_tool(f) for f in (get_customer_by_phone, transfer_to_human_agents, send_payment_request)]
NAMES = {t.name for t in TOOLS}


# --- case file ------------------------------------------------------------------------

def test_issue_classification():
    assert classify_issue("I can't send pictures to my friend") == ISSUE_MMS
    assert classify_issue("My internet is super slow") == ISSUE_DATA
    assert classify_issue("I have no service at all, no bars") == ISSUE_SERVICE


def test_checklist_progress_and_escalation():
    hist = [user("My mobile data is very slow"), agent("Are you travelling abroad right now?"),
            user("Yes, I'm in France"), agent("Please check whether a VPN is connected.")]
    cf = build_case_file(hist)
    assert cf.issue_type == ISSUE_DATA
    assert {"roaming", "vpn"} <= cf.covered
    assert "data_saver" in cf.remaining()
    assert cf.escalation_allowed()[0] is False


def test_policy_escalation_conditions():
    cf = build_case_file([user("No service, and my SIM says it is locked with a PUK code")])
    assert cf.escalation_allowed()[0]
    cf = build_case_file([user("I have no service"), agent(call="get_details_by_id", id="L1003"),
                          result(LINE_SUSPENDED_ENDED)])
    assert cf.unliftable_suspension and "L1003" in cf.suspended_lines_with_ended_contract
    assert build_case_file([result(BILLS)]).overdue_bills == {"B1002"}


# --- guards ---------------------------------------------------------------------------

def test_device_action_is_blocked_with_a_helpful_reason():
    hist = [user("My data is slow")]
    v = check_proposal(agent(call="run_speed_test"), build_case_file(hist), NAMES)
    assert v[0].code == "unknown_tool" and "CUSTOMER'S PHONE" in v[0].feedback


def test_made_up_phone_number_is_blocked_and_real_one_passes():
    hist = [user("My data is slow")]
    v = check_proposal(agent(call="get_customer_by_phone", phone_number="202-555-0186"),
                       build_case_file(hist), NAMES)
    assert v[0].code == "made_up_id"
    hist.append(user("My number is 555-123-2002"))
    assert check_proposal(agent(call="get_customer_by_phone", phone_number="5551232002"),
                          build_case_file(hist), NAMES) == []


def test_early_transfer_blocked_but_allowed_when_policy_requires():
    hist = [user("My data is slow")]
    v = check_proposal(agent(call="transfer_to_human_agents", summary="x"), build_case_file(hist), NAMES)
    assert v[0].code == "early_transfer" and "Data Saver" in v[0].feedback
    hist = [user("No service. My SIM is locked, it asks for a PIN")]
    assert check_proposal(agent(call="transfer_to_human_agents", summary="x"),
                          build_case_file(hist), NAMES) == []


def test_payment_request_needs_a_confirmed_overdue_bill():
    hist = [user("pay my bill"), agent(call="get_bills_for_customer", customer_id="C1001"), result(BILLS)]
    cf = build_case_file(hist)
    assert check_proposal(agent(call="send_payment_request", customer_id="C1001", bill_id="B1002"),
                          cf, NAMES) == []
    v = check_proposal(agent(call="send_payment_request", customer_id="C1001", bill_id="B1001"), cf, NAMES)
    assert v[0].code == "approval"


# --- v2: customer's line, abroad, phone roaming --------------------------------------

CUSTOMER = ('{"customer_id": "C1001", "full_name": "John Smith", "phone_number": "555-123-2002", '
            '"line_ids": ["L1001", "L1002", "L1003"]}')
L1001 = '{"line_id": "L1001", "phone_number": "555-123-2001", "status": "Active", "roaming_enabled": false}'
L1002 = '{"line_id": "L1002", "phone_number": "555-123-2002", "status": "Active", "roaming_enabled": false}'


def data_usage(line):
    return agent(call="get_data_usage", customer_id="C1001", line_id=line)


def test_wrong_line_is_blocked_until_the_customers_line_is_confirmed():
    hist = [user("My data is slow. I'm John Smith, 555-123-2002"),
            agent(call="get_customer_by_phone", phone_number="555-123-2002"), result(CUSTOMER)]
    v = check_proposal(data_usage("L1001"), build_case_file(hist), NAMES | {"get_data_usage"})
    assert v[0].code == "wrong_line" and "First confirm" in v[0].feedback
    hist += [agent(call="get_details_by_id", id="L1001"), result(L1001)]
    v = check_proposal(data_usage("L1001"), build_case_file(hist), NAMES | {"get_data_usage"})
    assert v[0].code == "wrong_line" and "5551232001" in v[0].feedback
    hist += [agent(call="get_details_by_id", id="L1002"), result(L1002)]
    cf = build_case_file(hist)
    assert cf.customer_line == "L1002"
    assert check_proposal(data_usage("L1002"), cf, NAMES | {"get_data_usage"}) == []
    v = check_proposal(data_usage("L1001"), cf, NAMES | {"get_data_usage"})
    assert "Use line_id=L1002" in v[0].feedback


def test_roaming_step_needs_the_abroad_question_not_just_the_word_roaming():
    hist = [user("My data is slow"), user("Mobile data is enabled, data roaming is enabled")]
    assert "roaming" not in build_case_file(hist).covered
    hist.append(agent("Are you travelling abroad at the moment?"))
    assert "roaming" in build_case_file(hist).covered


def test_abroad_and_phone_roaming_off_reach_the_case_notes():
    from support_agent.prompts import case_notes

    hist = [user("My data is slow. I'm currently abroad in France."),
            user("Mobile data enabled, data roaming is actually disabled, and Wi-Fi is off")]
    cf = build_case_file(hist)
    assert cf.abroad and cf.phone_roaming_off
    notes = case_notes(cf)
    assert "ABROAD" in notes and "toggle_roaming" in notes
    cf2 = build_case_file([user("My data is slow"), user("No, I'm at home in the United States")])
    assert cf2.abroad is False
    assert not build_case_file([user("data roaming is enabled, Wi-Fi radio is off")]).phone_roaming_off


# --- graph loop -------------------------------------------------------------------------

@pytest.fixture
def scripted(monkeypatch):
    script, prompts = [], []

    def fake_generate(model, tools, messages, call_name=None, **kw):
        prompts.append(messages[0].content)
        return script.pop(0)

    monkeypatch.setattr(G, "generate", fake_generate)
    return script, prompts


def test_guard_feedback_reaches_the_model_and_retry_is_used(scripted):
    script, prompts = scripted
    script += [agent(call="send_payment_request", customer_id="C9999", bill_id="B1"),
               agent("Could you tell me your phone number?")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert msg.content.startswith("Could you tell me")
    assert msg.raw_data["support_agent"]["llm_calls"] == 2
    assert "<correction>" in prompts[1] and "<case_notes>" in prompts[0]
    event = msg.raw_data["support_agent"]["events"][0]
    assert event["code"] == "made_up_id" and event["args"]["customer_id"] == "C9999"


def test_guessed_phone_number_becomes_a_question_without_retry(scripted):
    script, prompts = scripted
    script += [agent(call="get_customer_by_phone", phone_number="202-555-0186")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert not msg.tool_calls and "phone number" in msg.content and len(prompts) == 1
    assert msg.raw_data["support_agent"]["events"][-1]["code"] == "ask_for_phone_number"


def test_phone_action_is_rewritten_without_an_extra_llm_call(scripted):
    script, prompts = scripted
    script += [agent(call="grant_app_permission", app_name="messaging", permission="storage")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, [user("I can't send pictures")], 0)
    assert not msg.tool_calls and len(prompts) == 1
    assert "grant app permission (app_name = messaging, permission = storage)" in msg.content


def test_account_ids_are_left_out_of_phone_instructions(scripted):
    script, _ = scripted
    script += [agent(call="check_network_status", line_id="L1002", customer_id="C1001")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert "check network status?" in msg.content and "L1002" not in msg.content
    assert msg.raw_data["support_agent"]["events"][-1]["type"] == "rewrite"


def test_phone_action_retries_when_rewrite_is_off(scripted):
    script, prompts = scripted
    script += [agent(call="check_vpn_status")] * 3
    graph = G.build_graph("m", {}, TOOLS, "POLICY",
                          G.AgentConfig(max_retries=2, rewrite_device_calls=False))
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert len(prompts) == 3 and not msg.tool_calls and "check vpn status" in msg.content


def test_persistent_made_up_id_falls_back_to_asking(scripted):
    script, _ = scripted
    script += [agent(call="send_payment_request", customer_id="C9999", bill_id="B1")] * 3
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig(max_retries=2))
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert not msg.tool_calls and "phone number" in msg.content
    assert msg.raw_data["support_agent"]["events"][-1]["code"] == "ask_for_identifier"


def test_transfer_goes_through_after_block_limit(scripted):
    script, _ = scripted
    transfer = agent(call="transfer_to_human_agents", summary="x")
    script += [transfer]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig(max_blocked_transfers=2))
    msg, blocked = G.run_turn(graph, [user("My data is slow")], 2)
    assert msg.tool_calls[0].name == "transfer_to_human_agents" and blocked == 2


def test_guards_off_variant_passes_everything(scripted):
    script, prompts = scripted
    script += [agent(call="run_speed_test")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig(use_guards=False))
    msg, _ = G.run_turn(graph, [user("My data is slow")], 0)
    assert msg.tool_calls[0].name == "run_speed_test" and len(prompts) == 1


def test_multiple_tool_calls_are_trimmed_to_one(scripted):
    script, _ = scripted
    two = AssistantMessage(role="assistant", content=None, tool_calls=[
        ToolCall(id="a", name="get_customer_by_phone", arguments={"phone_number": "5551232002"}),
        ToolCall(id="b", name="transfer_to_human_agents", arguments={"summary": "x"})])
    script += [two]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, [user("my data is slow, number 555-123-2002")], 0)
    assert [c.name for c in msg.tool_calls] == ["get_customer_by_phone"]


# --- v3: layered checklists, data limit, blocked transfer -> next step ----------------

L1002_OVER = ('{"line_id": "L1002", "phone_number": "555-123-2002", "status": "Active", '
              '"plan_id": "P1002", "data_used_gb": 15.1, "data_refueling_gb": 0.0, "roaming_enabled": true}')
PLAN_P1002 = '{"plan_id": "P1002", "name": "Premium Plan", "data_limit_gb": 15.0}'


def mms_history():
    return [user("I can't send MMS messages. My number is 555-123-2002"),
            agent(call="get_customer_by_phone", phone_number="555-123-2002"), result(CUSTOMER),
            agent(call="get_details_by_id", id="L1002"), result(L1002_OVER)]


def test_mms_checklist_includes_service_and_data_layers():
    cf = build_case_file(mms_history())
    assert cf.issue_type == ISSUE_MMS
    assert {"sim", "roaming", "data_usage", "data_saver", "vpn"} <= set(cf.remaining())


def test_exceeded_data_limit_is_detected_and_flagged():
    from support_agent.prompts import case_notes

    hist = mms_history()
    assert build_case_file(hist).data_exceeded is None  # plan limit not known yet
    hist += [agent(call="get_details_by_id", id="P1002"), result(PLAN_P1002)]
    cf = build_case_file(hist)
    assert cf.data_exceeded == (15.1, 15.0) and "data_usage" in cf.covered
    assert "DATA LIMIT EXCEEDED on L1002" in case_notes(cf)
    refuelled = L1002_OVER.replace('"data_refueling_gb": 0.0', '"data_refueling_gb": 2.0')
    hist += [agent(call="get_details_by_id", id="L1002"), result(refuelled)]
    assert build_case_file(hist).data_exceeded is None


def test_blocked_transfer_becomes_the_next_question_without_llm_call(scripted):
    script, prompts = scripted
    hist = mms_history() + [agent(call="get_details_by_id", id="P1002"), result(PLAN_P1002),
                            user("I tried sending an MMS, it failed. Airplane mode is off."),
                            user("SIM is active and mobile data is enabled.")]
    script += [agent(call="transfer_to_human_agents", summary="tried everything")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, blocked = G.run_turn(graph, hist, 0)
    assert not msg.tool_calls and "abroad" in msg.content and len(prompts) == 1
    assert blocked == 1
    assert msg.raw_data["support_agent"]["events"][-1]["step"] == "roaming"


def test_blocked_transfer_with_agent_step_names_the_exact_call(scripted):
    script, prompts = scripted
    hist = mms_history() + [user("I tried sending an MMS, it failed. Airplane mode is off."),
                            user("SIM is active, mobile data is enabled. I'm not abroad, I'm at home.")]
    script += [agent(call="transfer_to_human_agents", summary="x"), agent("Let me check your data usage.")]
    graph = G.build_graph("m", {}, TOOLS, "POLICY", G.AgentConfig())
    msg, _ = G.run_turn(graph, hist, 0)
    assert len(prompts) == 2
    assert "get_data_usage(customer_id=C1001, line_id=L1002)" in prompts[1]
