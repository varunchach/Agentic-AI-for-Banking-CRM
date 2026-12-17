"""Deterministic Banking & WhatsApp Outreach Compliance Guardrail Engine."""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.data.models import Customer

PROHIBITED_CLAIM_PATTERNS = [
    r"\bguaranteed\s+approval\b",
    r"\b100%\s+approved\b",
    r"\bassured\s+sanction\b",
    r"\bno\s+credit\s+check\b",
    r"\brisk[-\s]?free\b",
]

PII_PATTERNS = [
    (
        r"\b(?:cibil(?:\s+score)?|credit\s+score)\s*(?:of|is|:)?\s*\d{3}\b",
        "Exact credit/CIBIL score disclosed in message",
    ),
    (r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", "PAN-like identifier detected in message"),
    (r"(?<!\d)\d{10,16}(?!\d)", "Raw 10+ digit phone or account number detected"),
]

MAX_WHATSAPP_CHARS = 650


class ComplianceReport(BaseModel):
    customer_id: str
    customer_name: str
    channel: str
    status: str  # PASS | WARNING | BLOCKED
    passed: bool
    violations: list[str]
    recommended_action: str | None = None


def validate_outreach(
    customer: Customer,
    message_text: str,
    channel: str = "WhatsApp",
) -> ComplianceReport:
    """Enforce opt-in/DND consent, fair-lending phrasing, PII redaction, and WhatsApp limits."""
    violations: list[str] = []
    status = "PASS"
    recommended_action: str | None = None
    norm_channel = channel.strip().lower()

    # 1. Hard Consent & DND Gate
    if norm_channel == "whatsapp":
        if customer.dnd_registered:
            violations.append("Customer is registered on DND (Do Not Disturb); digital outreach blocked.")
        if not customer.whatsapp_opt_in:
            violations.append("Customer has not opted in to WhatsApp outreach.")
        if violations:
            return ComplianceReport(
                customer_id=customer.customer_id,
                customer_name=customer.full_name,
                channel=channel,
                status="BLOCKED",
                passed=False,
                violations=violations,
                recommended_action=(
                    f"Do NOT send WhatsApp. Use customer's approved channel ({customer.preferred_channel})."
                ),
            )

    text = (message_text or "").strip()
    if not text:
        return ComplianceReport(
            customer_id=customer.customer_id,
            customer_name=customer.full_name,
            channel=channel,
            status="BLOCKED",
            passed=False,
            violations=["Message body is empty."],
            recommended_action="Draft a compliant personalized message before sending.",
        )

    # 2. Prohibited Fair-Lending Guarantee Claims
    for pattern in PROHIBITED_CLAIM_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            violations.append(f"Prohibited guarantee phrasing matched: '{pattern}'.")
            status = "BLOCKED"

    # 3. PII Protection
    for pattern, reason in PII_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            violations.append(reason)
            status = "BLOCKED"

    # 4. WhatsApp Length & Opt-out Footer
    if norm_channel == "whatsapp":
        if len(text) > MAX_WHATSAPP_CHARS:
            violations.append(
                f"Message length ({len(text)} chars) exceeds WhatsApp limit of {MAX_WHATSAPP_CHARS} chars."
            )
            if status != "BLOCKED":
                status = "WARNING"

        if not re.search(r"\b(stop|opt\s*out|unsubscribe)\b", text, flags=re.IGNORECASE):
            violations.append("Missing mandatory opt-out footer (e.g., 'Reply STOP to opt out').")
            if status != "BLOCKED":
                status = "WARNING"

    passed = status == "PASS"
    if not passed and not recommended_action:
        recommended_action = "Revise wording to remove policy violations and re-run validation."

    return ComplianceReport(
        customer_id=customer.customer_id,
        customer_name=customer.full_name,
        channel=channel,
        status=status,
        passed=passed,
        violations=violations,
        recommended_action=recommended_action,
    )
