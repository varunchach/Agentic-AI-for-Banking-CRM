"""FastAPI entrypoint for FinSight Agentic Banking CRM Copilot."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent.graph import BankingCRMAgent
from src.config import configure_langsmith_env, get_settings
from src.data.database import (
    delete_chat_session,
    fetch_crm_audit_logs,
    fetch_customer_by_id,
    fetch_customers,
    fetch_notes_by_customer_ids,
    fetch_transactions_by_customer_ids,
    get_chat_session,
    get_table_counts,
    init_db,
    list_chat_sessions,
    upsert_chat_session,
)
from src.data.seed import seed_database_if_empty
from src.services.customer_analytics import compute_customer_analytics
from src.services.segmentation import evaluate_customer_value
from src.tools.crm_tools import get_conversion_service, get_crm_connector, get_vector_store

UI_DIR = Path(__file__).resolve().parent.parent / "ui"

DEMO_PROMPTS = [
    {
        "id": "uc1_personal_loan",
        "label": "UC1: Personal Loan Leads (Core Prompt)",
        "tag": "Core Assignment",
        "prompt": (
            "Find high-value customers likely to convert for a personal loan this month "
            "and generate personalized WhatsApp messages."
        ),
    },
    {
        "id": "uc2_followup_compliance",
        "label": "UC2: Refine >70% & Exclude DND (Follow-up)",
        "tag": "Multi-Turn State",
        "prompt": (
            "Exclude any DND or non-opt-in customers, keep only leads above 70% conversion "
            "likelihood, and make the WhatsApp tone more formal while highlighting this month's zero processing fee."
        ),
    },
    {
        "id": "uc3_wealth_cross_sell",
        "label": "UC3: Platinum Idle-Cash Cross-Sell",
        "tag": "Extensibility",
        "prompt": (
            "Identify Platinum customers holding high idle cash or maturing FDs who are better "
            "suited for Private Wealth Advisory or a Signature Travel Credit Card upgrade rather than a loan, and draft WhatsApp outreach."
        ),
    },
    {
        "id": "uc4_customer_deep_dive",
        "label": "UC4: Customer 360 Brief (Priya Sharma)",
        "tag": "Single Customer",
        "prompt": (
            "Give me a complete pre-call RM brief on Priya Sharma including recent transactions, "
            "conversion drivers, eligible personal loan terms, and a compliant WhatsApp follow-up message."
        ),
    },
    {
        "id": "uc5_hubspot_sync_push",
        "label": "UC5: Sync HubSpot & Log Qualified Deal",
        "tag": "CRM Integration",
        "prompt": (
            "Sync latest contacts and notes from HubSpot CRM, identify the top personal loan lead, "
            "validate a personalized WhatsApp message, and log the Deal and outreach note back to HubSpot."
        ),
    },
]

_agent_instance: BankingCRMAgent | None = None


def get_agent() -> BankingCRMAgent:
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = BankingCRMAgent()
    return _agent_instance


def set_agent(agent: BankingCRMAgent | None) -> None:
    """Allow test suites to inject or reset the agent instance."""
    global _agent_instance
    _agent_instance = agent


def bootstrap_application() -> dict[str, Any]:
    """Initialize SQLite schema, deterministic seed data, hybrid vector KB, and ML model."""
    settings = get_settings()
    langsmith_active = configure_langsmith_env(settings)
    init_db()
    seed_stats = seed_database_if_empty()
    kb_chunks = get_vector_store().index_documents()
    ml_metrics = get_conversion_service().ensure_trained()
    return {
        "seed_stats": seed_stats,
        "kb_chunks": kb_chunks,
        "ml_metrics": ml_metrics,
        "langsmith_active": langsmith_active,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    bootstrap_application()
    get_agent()
    yield
    if _agent_instance is not None:
        _agent_instance.close()


app = FastAPI(
    title="FinSight — Agentic AI Banking CRM Copilot",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, description="Conversation thread ID")
    message: str = Field(..., min_length=1, max_length=2500, description="RM natural language query")


class CRMPushLeadRequest(BaseModel):
    customer_id: str = Field(..., description="Local customer ID (e.g. CUST-1001)")
    recommended_product: str = Field(..., description="Recommended banking product name")
    offer_amount: float | None = Field(default=None, description="Estimated offer value in INR")
    conversion_probability_pct: int = Field(default=0, ge=0, le=100)
    top_drivers: list[str] = Field(default_factory=list)
    outreach_message: str = Field(default="")
    compliance_status: str = Field(default="PASS")
    compliance_notes: str = Field(default="")


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    settings = get_settings()
    conv_service = get_conversion_service()
    if not conv_service.metrics:
        try:
            conv_service.ensure_trained()
        except Exception:
            pass

    counts = get_table_counts()
    return {
        "status": "ok",
        "customers_count": counts["customers"],
        "transactions_count": counts["transactions"],
        "notes_count": counts["notes"],
        "kb_chunks_count": counts["kb_chunks"],
        "ml_model_metrics": conv_service.metrics,
        "openai_configured": settings.has_valid_openai_key,
        "openai_model": settings.openai_model,
        "langsmith_enabled": settings.langsmith_enabled,
        "langsmith_project": settings.langchain_project,
        "hubspot_configured": settings.has_valid_hubspot_key,
    }


@app.get("/api/demo-prompts")
def list_demo_prompts():
    return {"prompts": DEMO_PROMPTS}


@app.get("/api/customers")
def list_customers(tier: str | None = None, limit: int = 75):
    customers = fetch_customers(order_by="customer_id ASC", limit=limit)
    cids = [c.customer_id for c in customers]
    tx_map = fetch_transactions_by_customer_ids(cids)

    items = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        val = evaluate_customer_value(c, analytics)
        if tier and val.tier.lower() != tier.lower():
            continue
        items.append(
            {
                "customer_id": c.customer_id,
                "full_name": c.full_name,
                "city": c.city,
                "occupation": c.occupation,
                "value_tier": val.tier,
                "value_score": val.value_score,
                "monthly_income": c.monthly_income,
                "avg_monthly_balance": c.avg_monthly_balance,
                "aum": c.aum,
                "credit_score": c.credit_score,
                "dti_ratio": analytics.dti_ratio,
                "big_ticket_spend_90d": analytics.big_ticket_spend_90d,
                "whatsapp_opt_in": c.whatsapp_opt_in,
                "dnd_registered": c.dnd_registered,
                "preferred_channel": c.preferred_channel,
            }
        )
    return {"count": len(items), "customers": items}


@app.get("/api/customers/{customer_id}")
def get_customer_detail(customer_id: str):
    cust = fetch_customer_by_id(customer_id)
    if not cust:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")

    txs = fetch_transactions_by_customer_ids([customer_id])[customer_id]
    notes = fetch_notes_by_customer_ids([customer_id])[customer_id]
    analytics = compute_customer_analytics(cust, txs)
    val = evaluate_customer_value(cust, analytics)

    return {
        "customer": {
            "customer_id": cust.customer_id,
            "full_name": cust.full_name,
            "phone_masked": cust.phone_masked,
            "age": cust.age,
            "city": cust.city,
            "occupation": cust.occupation,
            "employer_tier": cust.employer_tier,
            "monthly_income": cust.monthly_income,
            "avg_monthly_balance": cust.avg_monthly_balance,
            "aum": cust.aum,
            "credit_score": cust.credit_score,
            "relationship_tenure_months": cust.relationship_tenure_months,
            "existing_products": json.loads(cust.existing_products_json or "[]"),
            "whatsapp_opt_in": cust.whatsapp_opt_in,
            "dnd_registered": cust.dnd_registered,
            "preferred_channel": cust.preferred_channel,
        },
        "value_assessment": val.model_dump(),
        "analytics": analytics.model_dump(),
        "notes": [
            {
                "note_id": n.note_id,
                "note_date": n.note_date.isoformat(),
                "channel": n.channel,
                "life_event_tag": n.life_event_tag,
                "sentiment": n.sentiment,
                "summary": n.summary,
            }
            for n in notes
        ],
        "recent_transactions": [
            {
                "tx_id": t.tx_id,
                "tx_date": t.tx_date.isoformat(),
                "amount": t.amount,
                "tx_type": t.tx_type,
                "category": t.category,
                "merchant": t.merchant,
                "description": t.description,
            }
            for t in txs[:15]
        ],
    }


@app.get("/api/sessions")
def list_sessions():
    rows = list_chat_sessions(limit=30)
    return {
        "sessions": [
            {
                "session_id": r.session_id,
                "title": r.title,
                "created_at": r.created_at.isoformat(),
                "updated_at": r.updated_at.isoformat(),
                "turn_count": len(json.loads(r.messages_json or "[]")),
            }
            for r in rows
        ]
    }


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    row = get_chat_session(session_id)
    if not row:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": row.session_id,
        "title": row.title,
        "turns": json.loads(row.messages_json or "[]"),
    }


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    deleted = delete_chat_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": session_id}


@app.post("/api/chat")
def chat_endpoint(payload: ChatRequest):
    settings = get_settings()
    agent = get_agent()

    if agent._custom_llm is None and not settings.has_valid_openai_key:
        raise HTTPException(
            status_code=503,
            detail=(
                "OPENAI_API_KEY is not configured yet. Please open the local `.env` file, "
                "replace `your_openai_api_key_here` with your OpenAI API key, and restart the server."
            ),
        )

    session_id = payload.session_id or f"rm-{uuid.uuid4().hex[:10]}"
    user_message = payload.message.strip()

    try:
        turn_result = agent.run_turn(session_id=session_id, user_message=user_message)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    turn_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": user_message,
        "response": turn_result.model_dump(),
    }

    existing = get_chat_session(session_id)
    if existing is None:
        title = user_message[:64] + ("..." if len(user_message) > 64 else "")
        upsert_chat_session(session_id=session_id, title=title, messages_json=json.dumps([turn_record]))
    else:
        turns = json.loads(existing.messages_json or "[]")
        turns.append(turn_record)
        upsert_chat_session(
            session_id=session_id, title=existing.title, messages_json=json.dumps(turns)
        )

    return turn_result.model_dump()


@app.get("/api/crm/status")
def crm_status():
    connector = get_crm_connector()
    conn_info = connector.check_connection()
    audits = fetch_crm_audit_logs(limit=10)
    return {
        **conn_info,
        "audit_count": len(audits),
        "recent_audits": [
            {
                "audit_id": a.audit_id,
                "direction": a.direction,
                "action": a.action,
                "customer_id": a.customer_id,
                "external_id": a.external_id,
                "status": a.status,
                "created_at": a.created_at.isoformat(),
            }
            for a in audits
        ],
    }


@app.get("/api/crm/audit")
def crm_audit_logs(limit: int = 25):
    audits = fetch_crm_audit_logs(limit=limit)
    return {
        "count": len(audits),
        "audits": [
            {
                "audit_id": a.audit_id,
                "provider": a.provider,
                "direction": a.direction,
                "action": a.action,
                "customer_id": a.customer_id,
                "external_id": a.external_id,
                "status": a.status,
                "details": json.loads(a.details_json or "{}"),
                "created_at": a.created_at.isoformat(),
            }
            for a in audits
        ],
    }


def _require_hubspot_configured():
    connector = get_crm_connector()
    if not connector.is_configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "HUBSPOT_ACCESS_TOKEN is not configured yet. Add your HubSpot Private App token "
                "to `.env` (HUBSPOT_ACCESS_TOKEN=pat-...) and restart the server."
            ),
        )
    return connector


@app.post("/api/crm/sync")
def crm_sync(limit: int = 50):
    connector = _require_hubspot_configured()
    try:
        return connector.sync_contacts_and_notes(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HubSpot sync failed: {exc}") from exc


@app.post("/api/crm/push-lead")
def crm_push_lead(payload: CRMPushLeadRequest):
    connector = _require_hubspot_configured()
    try:
        return connector.push_lead_and_outreach(
            customer_id=payload.customer_id,
            recommended_product=payload.recommended_product,
            offer_amount=payload.offer_amount,
            conversion_probability_pct=payload.conversion_probability_pct,
            top_drivers=payload.top_drivers,
            outreach_message=payload.outreach_message,
            compliance_status=payload.compliance_status,
            compliance_notes=payload.compliance_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HubSpot push failed: {exc}") from exc


@app.post("/api/crm/seed-hubspot")
def crm_seed_hubspot(limit: int = 8):
    connector = _require_hubspot_configured()
    try:
        return connector.seed_anchor_contacts(limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"HubSpot seeding failed: {exc}") from exc
