"""Typed LangChain tools wrapping deterministic CRM, ML, RAG, and compliance services."""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.data.database import (
    fetch_customers,
    fetch_notes_by_customer_ids,
    fetch_transactions_by_customer_ids,
)
from src.data.vector_store import SQLiteHybridVectorStore
from src.integrations.hubspot import HubSpotCRMConnector
from src.services.compliance import validate_outreach
from src.services.conversion_model import ConversionModelService
from src.services.customer_analytics import compute_customer_analytics
from src.services.product_engine import recommend_products
from src.services.segmentation import evaluate_customer_value

_vector_store: SQLiteHybridVectorStore | None = None
_conversion_service: ConversionModelService | None = None
_crm_connector: HubSpotCRMConnector | None = None


def get_vector_store() -> SQLiteHybridVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = SQLiteHybridVectorStore()
    return _vector_store


def get_conversion_service() -> ConversionModelService:
    global _conversion_service
    if _conversion_service is None:
        _conversion_service = ConversionModelService()
    return _conversion_service


def get_crm_connector() -> HubSpotCRMConnector:
    global _crm_connector
    if _crm_connector is None:
        _crm_connector = HubSpotCRMConnector()
    return _crm_connector


def set_crm_connector(connector: HubSpotCRMConnector | None) -> None:
    """Allow unit tests to inject a mock-transport HubSpot connector."""
    global _crm_connector
    _crm_connector = connector


def reset_tool_singletons() -> None:
    """Reset tool singletons (used when switching DB/artifact paths in tests)."""
    global _vector_store, _conversion_service, _crm_connector
    _vector_store = None
    _conversion_service = None
    _crm_connector = None


def _load_customer_bundle(customer_ids: list[str] | None = None):
    customers = fetch_customers(customer_ids=customer_ids, order_by="customer_id ASC")
    if not customers:
        return [], {}, {}
    cids = [c.customer_id for c in customers]
    tx_map = fetch_transactions_by_customer_ids(cids)
    note_map = fetch_notes_by_customer_ids(cids)
    return customers, tx_map, note_map


class QueryCustomersInput(BaseModel):
    city: str | None = Field(default=None, description="Optional city filter, e.g. 'Mumbai'")
    min_income: float | None = Field(default=None, description="Minimum monthly income in INR")
    min_balance: float | None = Field(default=None, description="Minimum average monthly balance in INR")
    min_aum: float | None = Field(default=None, description="Minimum AUM in INR")
    min_credit_score: int | None = Field(default=None, description="Minimum credit score")
    whatsapp_opt_in_only: bool = Field(
        default=False, description="If true, return only WhatsApp opted-in customers"
    )
    exclude_dnd: bool = Field(default=False, description="If true, exclude DND-registered customers")
    existing_product: str | None = Field(
        default=None, description="Filter by existing product substring, e.g. 'Personal Loan'"
    )
    name_contains: str | None = Field(
        default=None, description="Case-insensitive substring match on customer full name"
    )
    limit: int = Field(default=25, ge=1, le=75, description="Max number of customers to return")


@tool("query_customers_and_transactions", args_schema=QueryCustomersInput)
def query_customers_and_transactions(
    city: str | None = None,
    min_income: float | None = None,
    min_balance: float | None = None,
    min_aum: float | None = None,
    min_credit_score: int | None = None,
    whatsapp_opt_in_only: bool = False,
    exclude_dnd: bool = False,
    existing_product: str | None = None,
    name_contains: str | None = None,
    limit: int = 25,
) -> str:
    """Query CRM SQLite database and summarize 6-month transaction analytics for matching customers."""
    customers = fetch_customers(
        city=city,
        min_income=min_income,
        min_balance=min_balance,
        min_aum=min_aum,
        min_credit_score=min_credit_score,
        whatsapp_opt_in_only=whatsapp_opt_in_only,
        exclude_dnd=exclude_dnd,
        existing_product=existing_product,
        name_contains=name_contains,
        order_by="aum DESC",
        limit=limit,
    )
    if not customers:
        return json.dumps({"count": 0, "customers": []})

    cids = [c.customer_id for c in customers]
    tx_map = fetch_transactions_by_customer_ids(cids)

    results = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        results.append(
            {
                "customer_id": c.customer_id,
                "full_name": c.full_name,
                "city": c.city,
                "occupation": c.occupation,
                "monthly_income": c.monthly_income,
                "avg_monthly_balance": c.avg_monthly_balance,
                "aum": c.aum,
                "credit_score": c.credit_score,
                "dti_ratio": analytics.dti_ratio,
                "big_ticket_spend_90d": analytics.big_ticket_spend_90d,
                "travel_dining_spend_90d": analytics.travel_dining_spend_90d,
                "top_spend_categories": analytics.top_spend_categories,
                "existing_products": json.loads(c.existing_products_json or "[]"),
                "whatsapp_opt_in": c.whatsapp_opt_in,
                "dnd_registered": c.dnd_registered,
                "preferred_channel": c.preferred_channel,
            }
        )

    return json.dumps({"count": len(results), "customers": results}, indent=2)


class HighValueInput(BaseModel):
    customer_ids: list[str] | Literal["ALL"] = Field(
        default="ALL",
        description="List of customer IDs to score, or 'ALL' to evaluate the full CRM base",
    )
    min_tier: Literal["Platinum", "Gold", "Silver"] = Field(
        default="Gold",
        description="Minimum tier filter ('Platinum' only, 'Gold' includes Platinum+Gold, or 'Silver' for all)",
    )


@tool("identify_high_value_customers", args_schema=HighValueInput)
def identify_high_value_customers(
    customer_ids: list[str] | Literal["ALL"] = "ALL",
    min_tier: Literal["Platinum", "Gold", "Silver"] = "Gold",
) -> str:
    """Compute composite Customer Value Scores and filter Platinum/Gold high-value relationships."""
    allowed_tiers = {
        "Platinum": {"Platinum"},
        "Gold": {"Platinum", "Gold"},
        "Silver": {"Platinum", "Gold", "Silver"},
    }[min_tier]

    target_ids = None if customer_ids == "ALL" else list(customer_ids)
    customers, tx_map, _ = _load_customer_bundle(target_ids)
    scored = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        val = evaluate_customer_value(c, analytics)
        if val.tier in allowed_tiers:
            scored.append(val.model_dump())

    scored.sort(key=lambda item: item["value_score"], reverse=True)
    return json.dumps({"count": len(scored), "min_tier": min_tier, "customers": scored[:30]}, indent=2)


class ConversionLikelihoodInput(BaseModel):
    customer_ids: list[str] = Field(description="Customer IDs to score for conversion likelihood")
    target_product: Literal[
        "personal_loan", "wealth_management", "credit_card_upgrade", "topup_loan"
    ] = Field(default="personal_loan", description="Target banking product for conversion scoring")
    min_probability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Optional minimum conversion probability filter (0.0 to 1.0, e.g. 0.70)",
    )


@tool("predict_conversion_likelihood", args_schema=ConversionLikelihoodInput)
def predict_conversion_likelihood(
    customer_ids: list[str],
    target_product: str = "personal_loan",
    min_probability: float = 0.0,
) -> str:
    """Run hybrid ML + heuristic propensity scoring with explainable conversion drivers."""
    service = get_conversion_service()
    service.ensure_trained()

    customers, tx_map, note_map = _load_customer_bundle(customer_ids)
    predictions = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        pred = service.predict(c, analytics, note_map[c.customer_id], target_product=target_product)
        if pred.probability >= min_probability:
            row = pred.model_dump()
            row["full_name"] = c.full_name
            row["whatsapp_opt_in"] = c.whatsapp_opt_in
            row["dnd_registered"] = c.dnd_registered
            predictions.append(row)

    predictions.sort(key=lambda item: item["probability"], reverse=True)
    return json.dumps(
        {
            "target_product": target_product,
            "model_metrics": service.metrics,
            "count": len(predictions),
            "predictions": predictions,
        },
        indent=2,
    )


class Customer360Input(BaseModel):
    customer_ids: list[str] = Field(description="Customer IDs to inspect in full 360 detail")


@tool("get_customer_360_and_notes", args_schema=Customer360Input)
def get_customer_360_and_notes(customer_ids: list[str]) -> str:
    """Retrieve complete Customer 360 profile, notable transactions, RM interaction notes, and consent flags."""
    customers, tx_map, note_map = _load_customer_bundle(customer_ids)
    profiles = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        val = evaluate_customer_value(c, analytics)
        notes = [
            {
                "note_date": n.note_date.isoformat(),
                "channel": n.channel,
                "life_event_tag": n.life_event_tag,
                "sentiment": n.sentiment,
                "summary": n.summary,
            }
            for n in note_map[c.customer_id]
        ]
        profiles.append(
            {
                "customer_id": c.customer_id,
                "full_name": c.full_name,
                "phone_masked": c.phone_masked,
                "age": c.age,
                "city": c.city,
                "occupation": c.occupation,
                "employer_tier": c.employer_tier,
                "value_tier": val.tier,
                "value_score": val.value_score,
                "monthly_income": c.monthly_income,
                "avg_monthly_balance": c.avg_monthly_balance,
                "aum": c.aum,
                "existing_emi_monthly": c.existing_emi_monthly,
                "dti_ratio": analytics.dti_ratio,
                "credit_card_utilization_pct": c.credit_card_utilization_pct,
                "relationship_tenure_months": c.relationship_tenure_months,
                "existing_products": json.loads(c.existing_products_json or "[]"),
                "whatsapp_opt_in": c.whatsapp_opt_in,
                "dnd_registered": c.dnd_registered,
                "preferred_language": c.preferred_language,
                "preferred_channel": c.preferred_channel,
                "last_contact_days_ago": c.last_contact_days_ago,
                "notable_recent_transactions": [
                    t.model_dump() for t in analytics.notable_recent_transactions
                ],
                "rm_notes": notes,
            }
        )
    return json.dumps({"count": len(profiles), "profiles": profiles}, indent=2)


class SearchKBInput(BaseModel):
    query: str = Field(description="Natural language query for banking policies, offers, or compliance rules")
    category: Literal["all", "product", "offer", "compliance"] = Field(
        default="all", description="Optional category filter"
    )
    top_k: int = Field(default=4, ge=1, le=8, description="Number of knowledge chunks to retrieve")


@tool("search_product_and_policy_kb", args_schema=SearchKBInput)
def search_product_and_policy_kb(
    query: str,
    category: Literal["all", "product", "offer", "compliance"] = "all",
    top_k: int = 4,
) -> str:
    """Search the Banking Product, Current Month Promo, and Outreach Compliance Knowledge Base."""
    store = get_vector_store()
    hits = store.search(query=query, category=None if category == "all" else category, top_k=top_k)
    return json.dumps({"query": query, "hits": hits}, indent=2)


class RecommendProductsInput(BaseModel):
    customer_ids: list[str] = Field(description="Customer IDs to compute product eligibility and offers for")
    target_product: str | None = Field(
        default=None,
        description="Optional preferred product code: personal_loan, wealth_management, credit_card_upgrade, topup_loan",
    )


@tool("recommend_suitable_products", args_schema=RecommendProductsInput)
def recommend_suitable_products(
    customer_ids: list[str],
    target_product: str | None = None,
) -> str:
    """Evaluate deterministic product eligibility, personalized loan limits, indicative APRs, and promos."""
    service = get_conversion_service()
    service.ensure_trained()

    customers, tx_map, note_map = _load_customer_bundle(customer_ids)
    output = []
    for c in customers:
        analytics = compute_customer_analytics(c, tx_map[c.customer_id])
        val = evaluate_customer_value(c, analytics)
        conv = service.predict(
            c, analytics, note_map[c.customer_id], target_product=target_product or "personal_loan"
        )
        recs = recommend_products(c, analytics, val, conv, target_product=target_product)
        output.append(
            {
                "customer_id": c.customer_id,
                "full_name": c.full_name,
                "value_tier": val.tier,
                "recommendations": [r.model_dump() for r in recs],
            }
        )
    return json.dumps({"count": len(output), "customer_recommendations": output}, indent=2)


class DraftItem(BaseModel):
    customer_id: str = Field(description="Target customer ID")
    message: str = Field(description="Drafted outreach message text")
    channel: str = Field(default="WhatsApp", description="Outreach channel, usually 'WhatsApp'")


class ValidateOutreachInput(BaseModel):
    drafts: list[DraftItem] = Field(description="List of drafted messages to validate against bank policy")


@tool("validate_whatsapp_outreach", args_schema=ValidateOutreachInput)
def validate_whatsapp_outreach(drafts: list[DraftItem]) -> str:
    """Run deterministic compliance checks (opt-in, DND, prohibited claims, PII, length, opt-out footer)."""
    ids = [d.customer_id for d in drafts]
    customers = fetch_customers(customer_ids=ids)
    cmap = {c.customer_id: c for c in customers}

    reports = []
    for draft in drafts:
        cust = cmap.get(draft.customer_id)
        if cust is None:
            reports.append(
                {
                    "customer_id": draft.customer_id,
                    "status": "BLOCKED",
                    "passed": False,
                    "violations": [f"Customer {draft.customer_id} not found in CRM."],
                    "recommended_action": "Verify customer_id.",
                }
            )
            continue
        rep = validate_outreach(cust, draft.message, channel=draft.channel)
        reports.append(rep.model_dump())

    return json.dumps({"reports": reports}, indent=2)


class SyncCRMInput(BaseModel):
    limit: int = Field(default=50, ge=1, le=100, description="Max contacts/notes to sync from HubSpot")


@tool("sync_crm_contacts_and_notes", args_schema=SyncCRMInput)
def sync_crm_contacts_and_notes(limit: int = 50) -> str:
    """Pull latest Contacts and RM Notes from external HubSpot CRM into local SQLite."""
    connector = get_crm_connector()
    if not connector.is_configured:
        return json.dumps(
            {
                "status": "NOT_CONFIGURED",
                "message": "HUBSPOT_ACCESS_TOKEN is not configured in .env; using local SQLite CRM records.",
            }
        )
    try:
        res = connector.sync_contacts_and_notes(limit=limit)
        return json.dumps(res, indent=2)
    except Exception as exc:
        return json.dumps({"status": "ERROR", "error": str(exc)})


class LogRMActionCRMInput(BaseModel):
    customer_id: str = Field(description="Local customer ID (e.g. CUST-1001)")
    recommended_product: str = Field(description="Recommended banking product name")
    offer_amount: float | None = Field(default=None, description="Indicative offer amount in INR")
    conversion_probability_pct: int = Field(default=0, ge=0, le=100, description="Predicted conversion %")
    top_drivers: list[str] = Field(default_factory=list, description="Key conversion drivers")
    outreach_message: str = Field(default="", description="Validated WhatsApp draft (empty if blocked)")
    compliance_status: str = Field(default="PASS", description="PASS, WARNING, or BLOCKED")
    compliance_notes: str = Field(default="", description="Violations or fallback channel note")


@tool("log_rm_action_to_crm", args_schema=LogRMActionCRMInput)
def log_rm_action_to_crm(
    customer_id: str,
    recommended_product: str,
    offer_amount: float | None = None,
    conversion_probability_pct: int = 0,
    top_drivers: list[str] | None = None,
    outreach_message: str = "",
    compliance_status: str = "PASS",
    compliance_notes: str = "",
) -> str:
    """Push qualified lead, HubSpot Deal, and compliance-checked RM Note back to HubSpot CRM."""
    connector = get_crm_connector()
    if not connector.is_configured:
        return json.dumps(
            {
                "status": "NOT_CONFIGURED",
                "message": "HUBSPOT_ACCESS_TOKEN is not configured in .env; skipping external CRM write-back.",
            }
        )
    try:
        res = connector.push_lead_and_outreach(
            customer_id=customer_id,
            recommended_product=recommended_product,
            offer_amount=offer_amount,
            conversion_probability_pct=conversion_probability_pct,
            top_drivers=top_drivers,
            outreach_message=outreach_message,
            compliance_status=compliance_status,
            compliance_notes=compliance_notes,
        )
        return json.dumps(res, indent=2)
    except Exception as exc:
        return json.dumps({"status": "ERROR", "error": str(exc)})


CRM_TOOLS = [
    query_customers_and_transactions,
    identify_high_value_customers,
    predict_conversion_likelihood,
    get_customer_360_and_notes,
    search_product_and_policy_kb,
    recommend_suitable_products,
    validate_whatsapp_outreach,
    sync_crm_contacts_and_notes,
    log_rm_action_to_crm,
]
