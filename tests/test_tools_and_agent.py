"""Integration tests for all 7 LangChain tools and multi-turn LangGraph orchestration."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from src.agent.graph import BankingCRMAgent
from src.agent.state import ExecutionPlan, LeadCard, OutreachMessageCard, SynthesizedTurnOutput
from src.tools.crm_tools import (
    get_customer_360_and_notes,
    identify_high_value_customers,
    predict_conversion_likelihood,
    query_customers_and_transactions,
    recommend_suitable_products,
    search_product_and_policy_kb,
    validate_whatsapp_outreach,
)


def test_all_seven_tools_directly(seeded_app):
    q_res = json.loads(query_customers_and_transactions.invoke({"min_income": 300000, "limit": 10}))
    assert q_res["count"] >= 5

    cids = [c["customer_id"] for c in q_res["customers"][:5]]
    hv_res = json.loads(identify_high_value_customers.invoke({"customer_ids": cids, "min_tier": "Gold"}))
    assert hv_res["count"] >= 1

    pred_res = json.loads(
        predict_conversion_likelihood.invoke({"customer_ids": cids, "target_product": "personal_loan"})
    )
    assert pred_res["count"] == len(cids)

    c360 = json.loads(get_customer_360_and_notes.invoke({"customer_ids": ["CUST-1001"]}))
    assert c360["profiles"][0]["full_name"] == "Priya Sharma"
    assert len(c360["profiles"][0]["rm_notes"]) >= 1

    kb_res = json.loads(
        search_product_and_policy_kb.invoke({"query": "personal loan eligibility", "category": "product"})
    )
    assert len(kb_res["hits"]) >= 1

    rec_res = json.loads(
        recommend_suitable_products.invoke({"customer_ids": ["CUST-1001"], "target_product": "personal_loan"})
    )
    assert rec_res["customer_recommendations"][0]["recommendations"][0]["product_code"] == "personal_loan"

    val_res = json.loads(
        validate_whatsapp_outreach.invoke(
            {
                "drafts": [
                    {
                        "customer_id": "CUST-1001",
                        "message": "Hi Priya, eligible for Personal Loan up to INR 25L at 10.25% p.a.* Reply STOP to opt out.",
                        "channel": "WhatsApp",
                    },
                    {
                        "customer_id": "CUST-1004",
                        "message": "Hi Vikram, personal loan offer. Reply STOP to opt out.",
                        "channel": "WhatsApp",
                    },
                ]
            }
        )
    )
    assert val_res["reports"][0]["status"] == "PASS"
    assert val_res["reports"][1]["status"] == "BLOCKED"


class DeterministicFakeCRMChatModel(BaseChatModel):
    """Fake ChatModel supporting bind_tools and with_structured_output for offline graph tests."""

    step_counter: int = 0

    @property
    def _llm_type(self) -> str:
        return "deterministic-fake-crm-llm"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        # Check whether the latest turn is a follow-up excluding DND
        human_texts = [str(m.content) for m in messages if getattr(m, "type", "") == "human"]
        latest_user = human_texts[-1] if human_texts else ""
        tool_msgs = [m for m in messages if getattr(m, "type", "") == "tool"]

        # Turn 2 follow-up: already has context, runs 1 validation tool then answers
        if "Exclude DND" in latest_user:
            if not any(getattr(m, "name", "") == "validate_whatsapp_outreach" and "formal" in str(m.content).lower() or len(tool_msgs) >= 4 for m in tool_msgs):
                ai = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_t2_1",
                            "name": "validate_whatsapp_outreach",
                            "args": {
                                "drafts": [
                                    {
                                        "customer_id": "CUST-1001",
                                        "message": "Dear Ms. Sharma, as a Platinum relationship client, you are pre-qualified for a Personal Loan up to INR 40,00,000 starting at 10.25% p.a.* with Zero Processing Fee this month. Reply STOP to opt out.",
                                        "channel": "WhatsApp",
                                    }
                                ]
                            },
                        }
                    ],
                )
                return ChatResult(generations=[ChatGeneration(message=ai)])
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Excluded DND/non-opt-in customers and updated Priya Sharma's WhatsApp draft to a formal tone."
                        )
                    )
                ]
            )

        # Turn 1: Execute full tool sequence
        called_names = [getattr(m, "name", "") for m in tool_msgs]
        if "query_customers_and_transactions" not in called_names:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "query_customers_and_transactions",
                        "args": {"min_income": 250000, "limit": 10},
                    }
                ],
            )
        elif "predict_conversion_likelihood" not in called_names:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_2",
                        "name": "predict_conversion_likelihood",
                        "args": {
                            "customer_ids": ["CUST-1001", "CUST-1004"],
                            "target_product": "personal_loan",
                        },
                    }
                ],
            )
        elif "validate_whatsapp_outreach" not in called_names:
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_3",
                        "name": "validate_whatsapp_outreach",
                        "args": {
                            "drafts": [
                                {
                                    "customer_id": "CUST-1001",
                                    "message": "Hi Priya, your home renovation plans look exciting! As a Platinum member you are pre-qualified up to INR 40,00,000 at 10.25% p.a.* with Zero Processing Fee this month. Reply STOP to opt out.",
                                    "channel": "WhatsApp",
                                },
                                {
                                    "customer_id": "CUST-1004",
                                    "message": "Hi Vikram, personal loan offer. Reply STOP to opt out.",
                                    "channel": "WhatsApp",
                                },
                            ]
                        },
                    }
                ],
            )
        else:
            ai = AIMessage(
                content="Identified Priya Sharma (PASS) and Vikram Mehta (BLOCKED - DND) for Personal Loan outreach."
            )
        return ChatResult(generations=[ChatGeneration(message=ai)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema: Any, **kwargs):
        if schema is ExecutionPlan:
            def _plan(msgs):
                text = str(msgs[-1].content)
                is_fu = "Exclude DND" in text
                return ExecutionPlan(
                    intent="Refine shortlist excluding DND" if is_fu else "Find high-value PL leads",
                    target_product="personal_loan",
                    is_followup=is_fu,
                    steps=["Query CRM", "Score ML conversion", "Validate WhatsApp compliance"],
                    filters_summary="Exclude DND" if is_fu else "High value PL",
                    outreach_requested=True,
                    tone="formal executive" if is_fu else "warm consultative",
                )
            return RunnableLambda(_plan)

        if schema is SynthesizedTurnOutput:
            def _synth(msgs):
                text = str(msgs[-1].content)
                if "Exclude DND" in text:
                    return SynthesizedTurnOutput(
                        reply_markdown="Filtered out DND leads; retained **Priya Sharma** with formal tone.",
                        leads=[
                            LeadCard(
                                customer_id="CUST-1001",
                                full_name="Priya Sharma",
                                city="Mumbai",
                                value_tier="Platinum",
                                value_score=86.5,
                                conversion_probability_pct=88,
                                conversion_band="High",
                                top_drivers=["RM note highlights 'Home Renovation' liquidity need"],
                                recommended_product="Personal Loan",
                                offer_summary="Up to INR 40,00,000 at 10.25% p.a.* (Zero Processing Fee)",
                            )
                        ],
                        outreach_messages=[
                            OutreachMessageCard(
                                customer_id="CUST-1001",
                                customer_name="Priya Sharma",
                                channel="WhatsApp",
                                message_text="Dear Ms. Sharma, as a Platinum relationship client, you are pre-qualified for a Personal Loan up to INR 40,00,000 starting at 10.25% p.a.* with Zero Processing Fee this month. Reply STOP to opt out.",
                                compliance_status="PASS",
                            )
                        ],
                        shortlisted_customer_ids=["CUST-1001"],
                    )
                return SynthesizedTurnOutput(
                    reply_markdown="Found **Priya Sharma** (PASS) and **Vikram Mehta** (BLOCKED due to DND).",
                    leads=[
                        LeadCard(
                            customer_id="CUST-1001",
                            full_name="Priya Sharma",
                            city="Mumbai",
                            value_tier="Platinum",
                            value_score=86.5,
                            conversion_probability_pct=88,
                            conversion_band="High",
                            top_drivers=["Home Renovation spend"],
                            recommended_product="Personal Loan",
                            offer_summary="Up to INR 40,00,000 at 10.25% p.a.*",
                        ),
                        LeadCard(
                            customer_id="CUST-1004",
                            full_name="Vikram Mehta",
                            city="Delhi",
                            value_tier="Platinum",
                            value_score=91.0,
                            conversion_probability_pct=85,
                            conversion_band="High",
                            top_drivers=["Home Renovation spend"],
                            recommended_product="Personal Loan",
                            offer_summary="Up to INR 40,00,000 at 10.25% p.a.*",
                            whatsapp_opt_in=False,
                            dnd_registered=True,
                        ),
                    ],
                    outreach_messages=[
                        OutreachMessageCard(
                            customer_id="CUST-1001",
                            customer_name="Priya Sharma",
                            channel="WhatsApp",
                            message_text="Hi Priya, your home renovation plans look exciting! Reply STOP to opt out.",
                            compliance_status="PASS",
                        ),
                        OutreachMessageCard(
                            customer_id="CUST-1004",
                            customer_name="Vikram Mehta",
                            channel="WhatsApp",
                            message_text="",
                            compliance_status="BLOCKED",
                            compliance_violations=["Customer is registered on DND"],
                            recommended_action="Use In-Branch channel",
                        ),
                    ],
                    shortlisted_customer_ids=["CUST-1001", "CUST-1004"],
                )
            return RunnableLambda(_synth)

        raise ValueError(f"Unsupported schema: {schema}")


def test_langgraph_multi_turn_state_and_trace(seeded_app, isolated_env):
    agent = BankingCRMAgent(
        llm=DeterministicFakeCRMChatModel(),
        checkpoint_db_path=str(isolated_env["ckpt_path"]),
    )
    try:
        t1 = agent.run_turn("session-1", "Find high-value customers for personal loan")
        assert t1.execution_plan.is_followup is False
        assert len(t1.leads) == 2
        assert t1.outreach_messages[1].compliance_status == "BLOCKED"
        assert any(ev.node == "tool" and ev.name == "validate_whatsapp_outreach" for ev in t1.trace)
        assert t1.working_context["shortlisted_customer_ids"] == ["CUST-1001", "CUST-1004"]

        t2 = agent.run_turn("session-1", "Exclude DND and make tone formal")
        assert t2.execution_plan.is_followup is True
        assert t2.execution_plan.tone == "formal executive"
        assert t2.working_context["shortlisted_customer_ids"] == ["CUST-1001"]
        assert len(t2.outreach_messages) == 1
        assert t2.outreach_messages[0].compliance_status == "PASS"
    finally:
        agent.close()
