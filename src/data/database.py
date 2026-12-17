"""Zero-setup SQLite persistence layer using Python stdlib `sqlite3` + Pydantic v2."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.config import get_settings
from src.data.models import (
    ChatSession,
    CRMContactLink,
    CRMSyncAudit,
    Customer,
    HistoricalCampaignOutcome,
    KnowledgeChunk,
    RMInteractionNote,
    Transaction,
)

# ---------------------------------------------------------------------------
# Schema & Connection Management
# ---------------------------------------------------------------------------

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    phone_masked TEXT NOT NULL,
    age INTEGER NOT NULL,
    city TEXT NOT NULL,
    occupation TEXT NOT NULL,
    employer_tier TEXT NOT NULL,
    monthly_income REAL NOT NULL,
    avg_monthly_balance REAL NOT NULL,
    aum REAL NOT NULL,
    credit_score INTEGER NOT NULL,
    relationship_tenure_months INTEGER NOT NULL,
    existing_products_json TEXT NOT NULL DEFAULT '[]',
    existing_emi_monthly REAL NOT NULL DEFAULT 0.0,
    credit_card_utilization_pct REAL NOT NULL DEFAULT 0.0,
    whatsapp_opt_in INTEGER NOT NULL DEFAULT 1,
    dnd_registered INTEGER NOT NULL DEFAULT 0,
    preferred_language TEXT NOT NULL DEFAULT 'English',
    preferred_channel TEXT NOT NULL DEFAULT 'WhatsApp',
    rm_assigned TEXT NOT NULL DEFAULT 'Aarav Kapoor',
    last_contact_days_ago INTEGER NOT NULL DEFAULT 30
);

CREATE TABLE IF NOT EXISTS transactions (
    tx_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    tx_date TEXT NOT NULL,
    amount REAL NOT NULL,
    tx_type TEXT NOT NULL,
    category TEXT NOT NULL,
    merchant TEXT NOT NULL,
    description TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_tx_customer ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(tx_date);

CREATE TABLE IF NOT EXISTS rm_interaction_notes (
    note_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    note_date TEXT NOT NULL,
    channel TEXT NOT NULL,
    summary TEXT NOT NULL,
    life_event_tag TEXT NOT NULL DEFAULT 'None',
    sentiment TEXT NOT NULL DEFAULT 'Neutral',
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_notes_customer ON rm_interaction_notes(customer_id);

CREATE TABLE IF NOT EXISTS historical_campaign_outcomes (
    record_id TEXT PRIMARY KEY,
    monthly_income REAL NOT NULL,
    avg_monthly_balance REAL NOT NULL,
    aum REAL NOT NULL,
    credit_score INTEGER NOT NULL,
    relationship_tenure_months INTEGER NOT NULL,
    dti_ratio REAL NOT NULL,
    credit_card_utilization_pct REAL NOT NULL,
    big_ticket_spend_90d REAL NOT NULL,
    balance_trend_pct REAL NOT NULL,
    has_life_event_signal INTEGER NOT NULL,
    last_contact_days_ago INTEGER NOT NULL,
    existing_product_count INTEGER NOT NULL,
    converted_personal_loan INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_name TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    embedding_json TEXT NOT NULL DEFAULT '[]',
    embedding_provider TEXT NOT NULL DEFAULT 'tfidf'
);
CREATE INDEX IF NOT EXISTS idx_kb_category ON knowledge_chunks(category);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New RM Session',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS crm_contact_links (
    customer_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    external_contact_id TEXT NOT NULL,
    synced_at TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS crm_sync_audit (
    audit_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    direction TEXT NOT NULL,
    action TEXT NOT NULL,
    customer_id TEXT,
    external_id TEXT,
    status TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""


def _resolve_sqlite_path(database_url: str | None = None) -> Path:
    url = database_url or get_settings().database_url
    for prefix in ("sqlite:///", "sqlite://"):
        if url.startswith(prefix):
            url = url[len(prefix) :]
            break
    path = Path(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def db_connection(database_url: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield a transactional sqlite3 connection with FK enforcement enabled."""
    conn = sqlite3.connect(str(_resolve_sqlite_path(database_url)), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(database_url: str | None = None) -> None:
    """Create SQLite tables and indexes if missing."""
    get_settings().data_dir.mkdir(parents=True, exist_ok=True)
    with db_connection(database_url) as conn:
        conn.executescript(SCHEMA_DDL)


# ---------------------------------------------------------------------------
# Customer, Transaction, Note & Historical Outcome Queries
# ---------------------------------------------------------------------------


def fetch_customers(
    *,
    customer_ids: list[str] | None = None,
    city: str | None = None,
    min_income: float | None = None,
    min_balance: float | None = None,
    min_aum: float | None = None,
    min_credit_score: int | None = None,
    whatsapp_opt_in_only: bool = False,
    exclude_dnd: bool = False,
    existing_product: str | None = None,
    name_contains: str | None = None,
    order_by: str = "customer_id ASC",
    limit: int | None = None,
    database_url: str | None = None,
) -> list[Customer]:
    """Query customers with optional structured CRM filters."""
    clauses: list[str] = []
    params: list[object] = []

    if customer_ids is not None:
        if not customer_ids:
            return []
        clauses.append(f"customer_id IN ({','.join('?' for _ in customer_ids)})")
        params.extend(customer_ids)
    if city:
        clauses.append("LOWER(city) LIKE ?")
        params.append(f"%{city.strip().lower()}%")
    if min_income is not None:
        clauses.append("monthly_income >= ?")
        params.append(min_income)
    if min_balance is not None:
        clauses.append("avg_monthly_balance >= ?")
        params.append(min_balance)
    if min_aum is not None:
        clauses.append("aum >= ?")
        params.append(min_aum)
    if min_credit_score is not None:
        clauses.append("credit_score >= ?")
        params.append(min_credit_score)
    if whatsapp_opt_in_only:
        clauses.append("whatsapp_opt_in = 1")
    if exclude_dnd:
        clauses.append("dnd_registered = 0")
    if name_contains:
        clauses.append("LOWER(full_name) LIKE ?")
        params.append(f"%{name_contains.strip().lower()}%")
    if existing_product:
        clauses.append("LOWER(existing_products_json) LIKE ?")
        params.append(f"%{existing_product.strip().lower()}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
    sql = f"SELECT * FROM customers {where_sql} ORDER BY {order_by} {limit_sql}"

    with db_connection(database_url) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [Customer.model_validate(dict(r)) for r in rows]


def fetch_customer_by_id(customer_id: str, database_url: str | None = None) -> Customer | None:
    res = fetch_customers(customer_ids=[customer_id], database_url=database_url)
    return res[0] if res else None


def fetch_transactions_by_customer_ids(
    customer_ids: list[str], database_url: str | None = None
) -> dict[str, list[Transaction]]:
    tx_map: dict[str, list[Transaction]] = {cid: [] for cid in customer_ids}
    if not customer_ids:
        return tx_map
    placeholders = ",".join("?" for _ in customer_ids)
    sql = f"SELECT * FROM transactions WHERE customer_id IN ({placeholders}) ORDER BY tx_date DESC"
    with db_connection(database_url) as conn:
        rows = conn.execute(sql, customer_ids).fetchall()
    for r in rows:
        tx_map[r["customer_id"]].append(Transaction.model_validate(dict(r)))
    return tx_map


def fetch_notes_by_customer_ids(
    customer_ids: list[str], database_url: str | None = None
) -> dict[str, list[RMInteractionNote]]:
    note_map: dict[str, list[RMInteractionNote]] = {cid: [] for cid in customer_ids}
    if not customer_ids:
        return note_map
    placeholders = ",".join("?" for _ in customer_ids)
    sql = f"SELECT * FROM rm_interaction_notes WHERE customer_id IN ({placeholders}) ORDER BY note_date DESC"
    with db_connection(database_url) as conn:
        rows = conn.execute(sql, customer_ids).fetchall()
    for r in rows:
        note_map[r["customer_id"]].append(RMInteractionNote.model_validate(dict(r)))
    return note_map


def fetch_historical_outcomes(database_url: str | None = None) -> list[HistoricalCampaignOutcome]:
    with db_connection(database_url) as conn:
        rows = conn.execute("SELECT * FROM historical_campaign_outcomes").fetchall()
    return [HistoricalCampaignOutcome.model_validate(dict(r)) for r in rows]


def get_table_counts(database_url: str | None = None) -> dict[str, int]:
    tables = {
        "customers": "customers",
        "transactions": "transactions",
        "notes": "rm_interaction_notes",
        "historical_outcomes": "historical_campaign_outcomes",
        "kb_chunks": "knowledge_chunks",
    }
    with db_connection(database_url) as conn:
        return {k: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]) for k, tbl in tables.items()}


# ---------------------------------------------------------------------------
# Hybrid Vector Knowledge Base
# ---------------------------------------------------------------------------


def fetch_knowledge_chunks(database_url: str | None = None) -> list[KnowledgeChunk]:
    with db_connection(database_url) as conn:
        rows = conn.execute("SELECT * FROM knowledge_chunks ORDER BY chunk_id").fetchall()
    return [KnowledgeChunk.model_validate(dict(r)) for r in rows]


def replace_knowledge_chunks(chunks: list[KnowledgeChunk], database_url: str | None = None) -> None:
    with db_connection(database_url) as conn:
        conn.execute("DELETE FROM knowledge_chunks")
        conn.executemany(
            """
            INSERT INTO knowledge_chunks (
                chunk_id, doc_name, category, title, content, metadata_json, embedding_json, embedding_provider
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.chunk_id,
                    c.doc_name,
                    c.category,
                    c.title,
                    c.content,
                    c.metadata_json,
                    c.embedding_json,
                    c.embedding_provider,
                )
                for c in chunks
            ],
        )


# ---------------------------------------------------------------------------
# UI Chat Session Persistence
# ---------------------------------------------------------------------------


def list_chat_sessions(limit: int = 30, database_url: str | None = None) -> list[ChatSession]:
    with db_connection(database_url) as conn:
        rows = conn.execute(
            "SELECT * FROM chat_sessions ORDER BY updated_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [ChatSession.model_validate(dict(r)) for r in rows]


def get_chat_session(session_id: str, database_url: str | None = None) -> ChatSession | None:
    with db_connection(database_url) as conn:
        r = conn.execute("SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)).fetchone()
    return ChatSession.model_validate(dict(r)) if r else None


def upsert_chat_session(
    session_id: str, title: str, messages_json: str, database_url: str | None = None
) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_connection(database_url) as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (session_id, title, created_at, updated_at, messages_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                messages_json = excluded.messages_json,
                updated_at = excluded.updated_at
            """,
            (session_id, title, now_iso, now_iso, messages_json),
        )


def delete_chat_session(session_id: str, database_url: str | None = None) -> bool:
    with db_connection(database_url) as conn:
        return conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)).rowcount > 0


# ---------------------------------------------------------------------------
# External CRM Link Mapping & Sync Audit Log
# ---------------------------------------------------------------------------


def get_crm_contact_link(
    customer_id: str, provider: str = "hubspot", database_url: str | None = None
) -> CRMContactLink | None:
    with db_connection(database_url) as conn:
        r = conn.execute(
            "SELECT * FROM crm_contact_links WHERE customer_id = ? AND provider = ?",
            (customer_id, provider),
        ).fetchone()
    return CRMContactLink.model_validate(dict(r)) if r else None


def save_crm_contact_link(
    customer_id: str,
    external_contact_id: str,
    provider: str = "hubspot",
    database_url: str | None = None,
) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_connection(database_url) as conn:
        conn.execute(
            """
            INSERT INTO crm_contact_links (customer_id, provider, external_contact_id, synced_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(customer_id) DO UPDATE SET
                provider = excluded.provider,
                external_contact_id = excluded.external_contact_id,
                synced_at = excluded.synced_at
            """,
            (customer_id, provider, external_contact_id, now_iso),
        )


def find_customer_by_external_id_or_name(
    external_contact_id: str,
    full_name: str,
    provider: str = "hubspot",
    database_url: str | None = None,
) -> Customer | None:
    with db_connection(database_url) as conn:
        link = conn.execute(
            "SELECT customer_id FROM crm_contact_links WHERE external_contact_id = ? AND provider = ?",
            (external_contact_id, provider),
        ).fetchone()
        if link is not None:
            return fetch_customer_by_id(link["customer_id"], database_url=database_url)
        row = conn.execute(
            "SELECT * FROM customers WHERE LOWER(full_name) = ? LIMIT 1",
            (full_name.strip().lower(),),
        ).fetchone()
    return Customer.model_validate(dict(row)) if row else None


def upsert_customer_from_crm(customer: Customer, database_url: str | None = None) -> None:
    with db_connection(database_url) as conn:
        conn.execute(
            """
            INSERT INTO customers (
                customer_id, full_name, phone_masked, age, city, occupation, employer_tier,
                monthly_income, avg_monthly_balance, aum, credit_score, relationship_tenure_months,
                existing_products_json, existing_emi_monthly, credit_card_utilization_pct,
                whatsapp_opt_in, dnd_registered, preferred_language, preferred_channel,
                rm_assigned, last_contact_days_ago
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(customer_id) DO UPDATE SET
                full_name = excluded.full_name,
                city = excluded.city,
                occupation = excluded.occupation,
                employer_tier = excluded.employer_tier,
                monthly_income = excluded.monthly_income
            """,
            (
                customer.customer_id, customer.full_name, customer.phone_masked, customer.age,
                customer.city, customer.occupation, customer.employer_tier, customer.monthly_income,
                customer.avg_monthly_balance, customer.aum, customer.credit_score,
                customer.relationship_tenure_months, customer.existing_products_json,
                customer.existing_emi_monthly, customer.credit_card_utilization_pct,
                int(customer.whatsapp_opt_in), int(customer.dnd_registered),
                customer.preferred_language, customer.preferred_channel,
                customer.rm_assigned, customer.last_contact_days_ago,
            ),
        )


def insert_rm_note_if_new(note: RMInteractionNote, database_url: str | None = None) -> bool:
    with db_connection(database_url) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO rm_interaction_notes (
                note_id, customer_id, note_date, channel, summary, life_event_tag, sentiment
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                note.note_id, note.customer_id, note.note_date.isoformat(),
                note.channel, note.summary, note.life_event_tag, note.sentiment,
            ),
        )
        return cur.rowcount > 0


def record_crm_audit(
    *,
    audit_id: str,
    provider: str,
    direction: str,
    action: str,
    customer_id: str | None,
    external_id: str | None,
    status: str,
    details_json: str,
    database_url: str | None = None,
) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_connection(database_url) as conn:
        conn.execute(
            """
            INSERT INTO crm_sync_audit (
                audit_id, provider, direction, action, customer_id, external_id, status, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (audit_id, provider, direction, action, customer_id, external_id, status, details_json, now_iso),
        )


def fetch_crm_audit_logs(limit: int = 25, database_url: str | None = None) -> list[CRMSyncAudit]:
    with db_connection(database_url) as conn:
        rows = conn.execute(
            "SELECT * FROM crm_sync_audit ORDER BY created_at DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [CRMSyncAudit.model_validate(dict(r)) for r in rows]
