"""Stateful multi-turn Agent Graph Orchestrator with SQLite checkpointing & LangSmith tracing."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
    messages_to_dict,
)
from langchain_openai import ChatOpenAI
from langsmith import traceable

from src.agent.prompts import (
    EXECUTOR_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    SYNTHESIZER_SYSTEM_PROMPT,
)
from src.agent.state import (
    AgentState,
    AgentTurnResponse,
    ExecutionPlan,
    SynthesizedTurnOutput,
    TraceEvent,
)
from src.config import configure_langsmith_env, get_settings
from src.tools.crm_tools import CRM_TOOLS

MAX_TOOL_STEPS = 12
TOOLS_BY_NAME = {t.name: t for t in CRM_TOOLS}


def _truncate(text: str, limit: int = 360) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _latest_human_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
            return str(msg.content)
    return ""


def _recent_turn_messages(messages: list[Any]) -> list[Any]:
    """Slice messages starting from the latest HumanMessage for clean turn grounding."""
    last_human_idx = 0
    for idx, msg in enumerate(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
            last_human_idx = idx
    return messages[last_human_idx:]


class SQLiteThreadCheckpointer:
    """Zero-setup SQLite persistence for multi-turn agent messages and working_context."""

    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_checkpoints (
                session_id TEXT PRIMARY KEY,
                messages_json TEXT NOT NULL DEFAULT '[]',
                working_context_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def load(self, session_id: str) -> tuple[list[Any], dict[str, Any]]:
        row = self._conn.execute(
            "SELECT messages_json, working_context_json FROM agent_checkpoints WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return [], {}
        raw_msgs = json.loads(row[0] or "[]")
        working_ctx = json.loads(row[1] or "{}")
        return messages_from_dict(raw_msgs), working_ctx

    def save(self, session_id: str, messages: list[Any], working_context: dict[str, Any]) -> None:
        serialized_msgs = json.dumps(messages_to_dict(messages))
        serialized_ctx = json.dumps(working_context)
        now_iso = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO agent_checkpoints (session_id, messages_json, working_context_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                messages_json = excluded.messages_json,
                working_context_json = excluded.working_context_json,
                updated_at = excluded.updated_at
            """,
            (session_id, serialized_msgs, serialized_ctx, now_iso),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


class BankingCRMAgent:
    """Stateful RM Copilot graph (Planner -> Agent <-> Tools -> Synthesizer) with SQLite memory."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        checkpoint_db_path: str | None = None,
    ) -> None:
        self._custom_llm = llm
        settings = get_settings()
        self.checkpoint_db_path = checkpoint_db_path or settings.checkpoint_db_path
        self._checkpointer = SQLiteThreadCheckpointer(self.checkpoint_db_path)

    def close(self) -> None:
        self._checkpointer.close()

    def _get_llm(self) -> BaseChatModel:
        if self._custom_llm is not None:
            return self._custom_llm
        settings = get_settings()
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.2,
        )

    @traceable(name="planner_node", run_type="chain")
    def _planner_node(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        llm = self._get_llm()
        user_query = _latest_human_text(state.get("messages", []))
        working_ctx = state.get("working_context") or {}

        prompt_msgs = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Prior working_context: {json.dumps(working_ctx)}\n\n"
                    f"Latest RM request: {user_query}"
                )
            ),
        ]

        try:
            structured_planner = llm.with_structured_output(ExecutionPlan)
            plan_obj = structured_planner.invoke(prompt_msgs)
            if isinstance(plan_obj, dict):
                plan_obj = ExecutionPlan(**plan_obj)
        except Exception:
            plan_obj = ExecutionPlan(
                intent=user_query[:120],
                target_product=working_ctx.get("active_product", "personal_loan"),
                is_followup=bool(working_ctx.get("shortlisted_customer_ids")),
                steps=[
                    "Query matching CRM customers & 6-month transactions",
                    "Segment high-value Platinum/Gold relationships",
                    "Score conversion likelihood with ML & heuristics",
                    "Retrieve policy/offer knowledge & recommend products",
                    "Draft & validate compliant personalized outreach",
                ],
                filters_summary="Default RM query parameters",
                outreach_requested=True,
                tone=working_ctx.get("last_tone", "warm consultative"),
            )

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        trace_event = TraceEvent(
            step_index=1,
            node="planner",
            name="task_decomposition",
            status="ok",
            duration_ms=elapsed,
            input_summary=_truncate(user_query, 180),
            output_summary=f"Product={plan_obj.target_product} | Followup={plan_obj.is_followup} | {len(plan_obj.steps)} steps",
        ).model_dump()

        return {
            "execution_plan": plan_obj.model_dump(),
            "turn_trace": [trace_event],
            "tool_step_count": 0,
            "final_response": None,
        }

    @traceable(name="agent_reasoning_node", run_type="chain")
    def _agent_node(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        llm = self._get_llm().bind_tools(CRM_TOOLS)
        plan = state.get("execution_plan") or {}
        working_ctx = state.get("working_context") or {}

        context_banner = (
            f"CURRENT EXECUTION PLAN:\n{json.dumps(plan, indent=2)}\n\n"
            f"PRIOR WORKING CONTEXT:\n{json.dumps(working_ctx, indent=2)}"
        )

        history = list(state.get("messages", []))
        invoke_messages = [
            SystemMessage(content=EXECUTOR_SYSTEM_PROMPT),
            SystemMessage(content=context_banner),
            *history,
        ]

        ai_msg = llm.invoke(invoke_messages)
        elapsed = round((time.perf_counter() - t0) * 1000, 1)

        trace = list(state.get("turn_trace") or [])
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        out_summary = (
            f"Requested tools: {', '.join(tc.get('name', '?') for tc in tool_calls)}"
            if tool_calls
            else _truncate(ai_msg.content or "Completed tool reasoning", 240)
        )
        trace.append(
            TraceEvent(
                step_index=len(trace) + 1,
                node="agent",
                name="reasoning_step",
                status="ok",
                duration_ms=elapsed,
                input_summary=f"History={len(history)} msgs | Step={state.get('tool_step_count', 0)}",
                output_summary=out_summary,
            ).model_dump()
        )

        return {"messages": [*history, ai_msg], "turn_trace": trace}

    @traceable(name="tools_execution_node", run_type="tool")
    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        messages = list(state.get("messages", []))
        last_ai = messages[-1]
        tool_calls = getattr(last_ai, "tool_calls", None) or []

        trace = list(state.get("turn_trace") or [])
        tool_messages: list[ToolMessage] = []
        steps = state.get("tool_step_count", 0)

        for tc in tool_calls:
            steps += 1
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            tc_id = tc.get("id", f"call_{steps}")
            t0 = time.perf_counter()
            status = "ok"

            tool_fn = TOOLS_BY_NAME.get(name)
            if tool_fn is None:
                result_str = json.dumps({"error": f"Unknown tool: {name}"})
                status = "error"
            else:
                try:
                    raw = tool_fn.invoke(args)
                    result_str = raw if isinstance(raw, str) else json.dumps(raw)
                except Exception as exc:
                    result_str = json.dumps({"error": str(exc)})
                    status = "error"

            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            trace.append(
                TraceEvent(
                    step_index=len(trace) + 1,
                    node="tool",
                    name=name,
                    status=status,
                    duration_ms=elapsed,
                    input_summary=_truncate(json.dumps(args), 260),
                    output_summary=_truncate(result_str, 320),
                ).model_dump()
            )
            tool_messages.append(ToolMessage(content=result_str, tool_call_id=tc_id, name=name))

        return {
            "messages": [*messages, *tool_messages],
            "turn_trace": trace,
            "tool_step_count": steps,
        }

    @traceable(name="synthesizer_node", run_type="chain")
    def _synthesizer_node(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        llm = self._get_llm()
        turn_msgs = _recent_turn_messages(list(state.get("messages", [])))
        plan_dict = state.get("execution_plan") or {}
        working_ctx = dict(state.get("working_context") or {})

        evidence_lines: list[str] = []
        last_ai_text = ""
        for m in turn_msgs:
            if isinstance(m, HumanMessage) or getattr(m, "type", None) == "human":
                evidence_lines.append(f"USER_REQUEST: {m.content}")
            elif isinstance(m, ToolMessage) or getattr(m, "type", None) == "tool":
                tname = getattr(m, "name", "tool")
                evidence_lines.append(f"TOOL_OUTPUT[{tname}]: {m.content}")
            elif isinstance(m, AIMessage) or getattr(m, "type", None) == "ai":
                if m.content:
                    last_ai_text = str(m.content)
                    evidence_lines.append(f"AGENT_ANALYSIS: {m.content}")

        synth_prompt = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"EXECUTION_PLAN:\n{json.dumps(plan_dict, indent=2)}\n\n"
                    f"TURN_EVIDENCE:\n" + "\n\n".join(evidence_lines)
                )
            ),
        ]

        try:
            structured_synth = llm.with_structured_output(SynthesizedTurnOutput)
            synth = structured_synth.invoke(synth_prompt)
            if isinstance(synth, dict):
                synth = SynthesizedTurnOutput(**synth)
        except Exception:
            synth = SynthesizedTurnOutput(
                reply_markdown=last_ai_text or "Completed CRM analysis.",
                leads=[],
                outreach_messages=[],
                shortlisted_customer_ids=working_ctx.get("shortlisted_customer_ids", []),
            )

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        trace = list(state.get("turn_trace") or [])
        trace.append(
            TraceEvent(
                step_index=len(trace) + 1,
                node="synthesizer",
                name="grounded_response_synthesis",
                status="ok",
                duration_ms=elapsed,
                input_summary=f"Grounded across {len(turn_msgs)} turn messages",
                output_summary=(
                    f"Leads={len(synth.leads)} | Outreach={len(synth.outreach_messages)} | "
                    f"Shortlisted={len(synth.shortlisted_customer_ids)}"
                ),
            ).model_dump()
        )

        new_working_ctx = {
            "shortlisted_customer_ids": synth.shortlisted_customer_ids
            or [lead.customer_id for lead in synth.leads]
            or working_ctx.get("shortlisted_customer_ids", []),
            "active_product": plan_dict.get("target_product")
            or working_ctx.get("active_product", "personal_loan"),
            "last_tone": plan_dict.get("tone") or working_ctx.get("last_tone", "warm consultative"),
        }

        final_payload = AgentTurnResponse(
            session_id=state["session_id"],
            execution_plan=ExecutionPlan(**plan_dict),
            reply_markdown=synth.reply_markdown,
            leads=synth.leads,
            outreach_messages=synth.outreach_messages,
            trace=[TraceEvent(**ev) for ev in trace],
            working_context=new_working_ctx,
        ).model_dump()

        return {
            "turn_trace": trace,
            "working_context": new_working_ctx,
            "final_response": final_payload,
        }

    @traceable(name="banking_crm_rm_turn", tags=["banking-crm", "rm-copilot"])
    def run_turn(self, session_id: str, user_message: str) -> AgentTurnResponse:
        """Execute one stateful RM conversation turn with SQLite checkpointing & LangSmith tracing."""
        configure_langsmith_env()
        prior_messages, prior_ctx = self._checkpointer.load(session_id)

        state: AgentState = {
            "messages": [*prior_messages, HumanMessage(content=user_message)],
            "session_id": session_id,
            "execution_plan": None,
            "working_context": prior_ctx,
            "turn_trace": [],
            "tool_step_count": 0,
            "final_response": None,
        }

        # 1. Planner node
        state.update(self._planner_node(state))

        # 2. Agent <-> Tools reasoning loop
        while True:
            state.update(self._agent_node(state))
            last_ai = state["messages"][-1]
            tool_calls = getattr(last_ai, "tool_calls", None) or []
            if tool_calls and state["tool_step_count"] < MAX_TOOL_STEPS:
                state.update(self._tools_node(state))
            else:
                break

        # 3. Synthesizer node
        state.update(self._synthesizer_node(state))

        # 4. Persist thread state for follow-up turns
        self._checkpointer.save(session_id, state["messages"], state["working_context"])

        return AgentTurnResponse(**state["final_response"])
