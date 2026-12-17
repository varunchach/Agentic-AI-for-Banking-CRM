"""Pydantic domain models for Banking CRM entities, transactions, notes, KB, and sessions."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel


class Customer(BaseModel):
    customer_id: str
    full_name: str
    phone_masked: str
    age: int
    city: str
    occupation: str
    employer_tier: str
    monthly_income: float
    avg_monthly_balance: float
    aum: float
    credit_score: int
    relationship_tenure_months: int
    existing_products_json: str = "[]"
    existing_emi_monthly: float = 0.0
    credit_card_utilization_pct: float = 0.0
    whatsapp_opt_in: bool = True
    dnd_registered: bool = False
    preferred_language: str = "English"
    preferred_channel: str = "WhatsApp"
    rm_assigned: str = "Aarav Kapoor"
    last_contact_days_ago: int = 30


class Transaction(BaseModel):
    tx_id: str
    customer_id: str
    tx_date: date
    amount: float
    tx_type: str  # CREDIT or DEBIT
    category: str
    merchant: str
    description: str


class RMInteractionNote(BaseModel):
    note_id: str
    customer_id: str
    note_date: date
    channel: str
    summary: str
    life_event_tag: str = "None"
    sentiment: str = "Neutral"


class HistoricalCampaignOutcome(BaseModel):
    record_id: str
    monthly_income: float
    avg_monthly_balance: float
    aum: float
    credit_score: int
    relationship_tenure_months: int
    dti_ratio: float
    credit_card_utilization_pct: float
    big_ticket_spend_90d: float
    balance_trend_pct: float
    has_life_event_signal: int
    last_contact_days_ago: int
    existing_product_count: int
    converted_personal_loan: int


class KnowledgeChunk(BaseModel):
    chunk_id: str
    doc_name: str
    category: str
    title: str
    content: str
    metadata_json: str = "{}"
    embedding_json: str = "[]"
    embedding_provider: str = "tfidf"


class ChatSession(BaseModel):
    session_id: str
    title: str = "New RM Session"
    created_at: datetime
    updated_at: datetime
    messages_json: str = "[]"


class CRMContactLink(BaseModel):
    customer_id: str
    provider: str
    external_contact_id: str
    synced_at: datetime


class CRMSyncAudit(BaseModel):
    audit_id: str
    provider: str
    direction: str  # inbound | outbound
    action: str
    customer_id: str | None = None
    external_id: str | None = None
    status: str
    details_json: str = "{}"
    created_at: datetime
