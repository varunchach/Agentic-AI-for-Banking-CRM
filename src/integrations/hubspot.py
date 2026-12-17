"""Bi-directional HubSpot CRM v3 Connector (Contacts, Deals, and RM Notes)."""

from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any

import httpx

from src.config import get_settings
from src.data.database import (
    fetch_customer_by_id,
    fetch_customers,
    fetch_notes_by_customer_ids,
    find_customer_by_external_id_or_name,
    get_crm_contact_link,
    insert_rm_note_if_new,
    record_crm_audit,
    save_crm_contact_link,
    upsert_customer_from_crm,
)
from src.data.models import Customer, RMInteractionNote
from src.integrations.base import CRMConnector

CONTACT_PROPERTIES = (
    "firstname,lastname,email,phone,city,jobtitle,company,hs_lead_status,annualrevenue"
)

# HubSpot CRM v3 standard association type IDs
ASSOC_DEAL_TO_CONTACT = 3
ASSOC_NOTE_TO_CONTACT = 202
ASSOC_NOTE_TO_DEAL = 214

_LIFE_EVENT_RULES: list[tuple[tuple[str, ...], str]] = [
    (("renovat", "interior", "remodel", "house"), "Home Renovation"),
    (("tuition", "university", "education", "masters"), "Child Overseas Education"),
    (("medical", "clinic", "hospital", "surgery"), "Medical Practice Upgrade"),
    (("wedding", "marriage"), "Family Wedding"),
    (("fd", "fixed deposit", "matur", "idle cash", "wealth"), "FD Maturity & Surplus Liquidity"),
    (("travel", "europe", "forex", "flight", "lounge"), "International Travel"),
]


def _assoc(target_id: str, type_id: int) -> dict[str, Any]:
    """Build a HubSpot v3 association object."""
    return {
        "to": {"id": target_id},
        "types": [{"associationCategory": "HUBSPOT_DEFINED", "associationTypeId": type_id}],
    }


def _mask_phone(raw_phone: str | None) -> str:
    digits = re.sub(r"\D", "", raw_phone or "")
    return f"+91-9XXXX-XX{digits[-3:]}" if len(digits) >= 4 else "+91-9XXXX-XX000"


def _split_name(full_name: str) -> tuple[str, str]:
    parts = (full_name or "").strip().split(None, 1)
    if not parts:
        return "Banking", "Client"
    return (parts[0], "Client") if len(parts) == 1 else (parts[0], parts[1])


def _infer_life_event(note_body: str) -> str:
    text = (note_body or "").lower()
    for keywords, tag in _LIFE_EVENT_RULES:
        if any(k in text for k in keywords):
            return tag
    return "CRM Synced Note"


class HubSpotCRMConnector(CRMConnector):
    """HubSpot CRM v3 Private App integration (supports `httpx.MockTransport` for offline tests)."""

    provider = "hubspot"

    def __init__(
        self,
        access_token: str | None = None,
        base_url: str | None = None,
        database_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        self._explicit_token = access_token
        self.base_url = (base_url or settings.hubspot_base_url).rstrip("/")
        self.database_url = database_url
        self._transport = transport
        self.pipeline = settings.hubspot_deal_pipeline
        self.deal_stage = settings.hubspot_deal_stage
        self._resolved_pipeline_stage: tuple[str, str] | None = None

    @property
    def _token(self) -> str:
        return self._explicit_token if self._explicit_token is not None else get_settings().hubspot_access_token

    @property
    def is_configured(self) -> bool:
        if self._explicit_token is not None:
            tok = self._explicit_token.strip().lower()
            return bool(tok) and not tok.startswith("your_")
        return get_settings().has_valid_hubspot_key

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
            timeout=15.0,
            transport=self._transport,
        )

    def _require_configured(self) -> None:
        if not self.is_configured:
            raise RuntimeError("HUBSPOT_ACCESS_TOKEN is not configured. Set a HubSpot Private App token in `.env`.")

    @staticmethod
    def _raise_for_hubspot_status(resp: httpx.Response, operation: str) -> None:
        if resp.status_code < 400:
            return
        if resp.status_code == 403 and "scopes" in resp.text.lower():
            raise RuntimeError(
                f"HubSpot {operation} blocked (403 MISSING_SCOPES). Enable write scopes "
                "`crm.objects.contacts.write` and `crm.objects.deals.write` on your HubSpot key."
            )
        resp.raise_for_status()

    def _resolve_deal_stage(self, client: httpx.Client) -> tuple[str, str]:
        """Auto-discover the portal's first open Deal stage ID (e.g., Retail Sales `4860619510`)."""
        if self._resolved_pipeline_stage is not None:
            return self._resolved_pipeline_stage
        try:
            resp = client.get("/crm/v3/pipelines/deals")
            if resp.status_code == 200:
                pipelines = resp.json().get("results", [])
                chosen = next((p for p in pipelines if p.get("id") == self.pipeline), None) or (
                    pipelines[0] if pipelines else None
                )
                if chosen:
                    stages = sorted(chosen.get("stages") or [], key=lambda s: s.get("displayOrder", 0))
                    open_stage = next(
                        (s for s in stages if str((s.get("metadata") or {}).get("isClosed", "false")).lower() != "true"),
                        stages[0] if stages else None,
                    )
                    if open_stage and open_stage.get("id"):
                        self._resolved_pipeline_stage = (str(chosen["id"]), str(open_stage["id"]))
                        return self._resolved_pipeline_stage
        except Exception:
            pass
        self._resolved_pipeline_stage = (self.pipeline, self.deal_stage)
        return self._resolved_pipeline_stage

    def check_connection(self) -> dict[str, Any]:
        if not self.is_configured:
            return {
                "provider": self.provider,
                "configured": False,
                "connected": False,
                "message": "HUBSPOT_ACCESS_TOKEN is still a placeholder in .env.",
            }
        try:
            with self._client() as client:
                resp = client.get("/crm/v3/objects/contacts", params={"limit": 1})
                if resp.status_code == 200:
                    return {"provider": self.provider, "configured": True, "connected": True, "message": "Connected to HubSpot CRM v3 API."}
                return {"provider": self.provider, "configured": True, "connected": False, "message": f"HubSpot HTTP {resp.status_code}: {resp.text[:160]}"}
        except Exception as exc:
            return {"provider": self.provider, "configured": True, "connected": False, "message": f"HubSpot connection error: {exc}"}

    def sync_contacts_and_notes(self, limit: int = 50) -> dict[str, Any]:
        """Pull HubSpot Contacts & Notes and upsert into local SQLite CRM."""
        self._require_configured()
        page_limit = min(100, max(1, limit))

        with self._client() as client:
            c_resp = client.get("/crm/v3/objects/contacts", params={"limit": page_limit, "properties": CONTACT_PROPERTIES})
            c_resp.raise_for_status()
            hs_contacts = c_resp.json().get("results", [])

            n_resp = client.get(
                "/crm/v3/objects/notes",
                params={"limit": page_limit, "properties": "hs_note_body,hs_timestamp", "associations": "contacts"},
            )
            hs_notes = n_resp.json().get("results", []) if n_resp.status_code == 200 else []

        imported_contacts = updated_contacts = imported_notes = 0
        synced_customer_ids: list[str] = []
        ext_to_local: dict[str, str] = {}

        for item in hs_contacts:
            ext_id = str(item["id"])
            props = item.get("properties") or {}
            full_name = f"{(props.get('firstname') or '').strip()} {(props.get('lastname') or '').strip()}".strip()
            full_name = full_name or props.get("email") or f"HubSpot Contact {ext_id}"

            existing = find_customer_by_external_id_or_name(
                ext_id, full_name, provider=self.provider, database_url=self.database_url
            )
            try:
                monthly_income = round(float(props["annualrevenue"]) / 12.0, 2) if props.get("annualrevenue") else None
            except (TypeError, ValueError):
                monthly_income = None

            if existing is not None:
                updated = existing.model_copy(
                    update={
                        "city": props.get("city") or existing.city,
                        "occupation": props.get("jobtitle") or existing.occupation,
                        "employer_tier": props.get("company") or existing.employer_tier,
                        "monthly_income": monthly_income or existing.monthly_income,
                    }
                )
                upsert_customer_from_crm(updated, database_url=self.database_url)
                local_id = existing.customer_id
                updated_contacts += 1
            else:
                local_id = f"CUST-HS-{ext_id}"
                inc = monthly_income or 220000.0
                new_cust = Customer(
                    customer_id=local_id,
                    full_name=full_name,
                    phone_masked=_mask_phone(props.get("phone")),
                    age=38,
                    city=props.get("city") or "Mumbai",
                    occupation=props.get("jobtitle") or "Senior Professional",
                    employer_tier=props.get("company") or "HubSpot Enterprise",
                    monthly_income=inc,
                    avg_monthly_balance=round(inc * 4.5, 2),
                    aum=round(inc * 14.0, 2),
                    credit_score=775,
                    relationship_tenure_months=42,
                    existing_products_json=json.dumps(["Privilege Savings", "Credit Card"]),
                    existing_emi_monthly=round(inc * 0.14, 2),
                    credit_card_utilization_pct=25.0,
                )
                upsert_customer_from_crm(new_cust, database_url=self.database_url)
                imported_contacts += 1

            save_crm_contact_link(local_id, ext_id, provider=self.provider, database_url=self.database_url)
            ext_to_local[ext_id] = local_id
            synced_customer_ids.append(local_id)

        for note_item in hs_notes:
            ext_nid = str(note_item["id"])
            props = note_item.get("properties") or {}
            body = (props.get("hs_note_body") or "").strip()
            if not body:
                continue
            assoc_contacts = ((note_item.get("associations") or {}).get("contacts") or {}).get("results") or []
            for assoc in assoc_contacts:
                local_cid = ext_to_local.get(str(assoc.get("id", "")))
                if not local_cid:
                    continue
                try:
                    note_dt = (
                        datetime.fromisoformat(str(props["hs_timestamp"]).replace("Z", "+00:00")).date()
                        if props.get("hs_timestamp")
                        else date.today()
                    )
                except ValueError:
                    note_dt = date.today()

                if insert_rm_note_if_new(
                    RMInteractionNote(
                        note_id=f"HS-NOTE-{ext_nid}-{local_cid}",
                        customer_id=local_cid,
                        note_date=note_dt,
                        channel="HubSpot CRM",
                        summary=body[:1000],
                        life_event_tag=_infer_life_event(body),
                        sentiment="Positive",
                    ),
                    database_url=self.database_url,
                ):
                    imported_notes += 1

        audit_id = f"AUD-{uuid.uuid4().hex[:10]}"
        summary = {
            "provider": self.provider,
            "fetched_contacts": len(hs_contacts),
            "imported_contacts": imported_contacts,
            "updated_contacts": updated_contacts,
            "imported_notes": imported_notes,
            "synced_customer_ids": synced_customer_ids,
            "audit_id": audit_id,
        }
        record_crm_audit(
            audit_id=audit_id, provider=self.provider, direction="inbound",
            action="sync_contacts_and_notes", customer_id=None, external_id=None,
            status="SUCCESS", details_json=json.dumps(summary), database_url=self.database_url,
        )
        return summary

    def _upsert_hubspot_contact(self, client: httpx.Client, customer: Customer) -> str:
        link = get_crm_contact_link(customer.customer_id, provider=self.provider, database_url=self.database_url)
        first, last = _split_name(customer.full_name)
        properties = {
            "firstname": first,
            "lastname": last,
            "city": customer.city,
            "jobtitle": customer.occupation,
            "company": customer.employer_tier,
            "annualrevenue": str(int(customer.monthly_income * 12)),
            "hs_lead_status": "OPEN_DEAL",
        }

        ext_id = link.external_contact_id if link else None
        if not ext_id:
            search_resp = client.post(
                "/crm/v3/objects/contacts/search",
                json={
                    "filterGroups": [{
                        "filters": [
                            {"propertyName": "firstname", "operator": "EQ", "value": first},
                            {"propertyName": "lastname", "operator": "EQ", "value": last},
                        ]
                    }],
                    "limit": 1,
                },
            )
            if search_resp.status_code == 200 and search_resp.json().get("results"):
                ext_id = str(search_resp.json()["results"][0]["id"])

        if ext_id:
            patch_resp = client.patch(f"/crm/v3/objects/contacts/{ext_id}", json={"properties": properties})
            if patch_resp.status_code in (200, 201):
                save_crm_contact_link(customer.customer_id, ext_id, provider=self.provider, database_url=self.database_url)
                return ext_id

        create_resp = client.post("/crm/v3/objects/contacts", json={"properties": properties})
        self._raise_for_hubspot_status(create_resp, "create contact")
        new_id = str(create_resp.json()["id"])
        save_crm_contact_link(customer.customer_id, new_id, provider=self.provider, database_url=self.database_url)
        return new_id

    def push_lead_and_outreach(
        self,
        *,
        customer_id: str,
        recommended_product: str,
        offer_amount: float | None = None,
        conversion_probability_pct: int = 0,
        top_drivers: list[str] | None = None,
        outreach_message: str = "",
        compliance_status: str = "PASS",
        compliance_notes: str = "",
    ) -> dict[str, Any]:
        """Upsert Contact, create associated Deal, and log compliance-checked RM Note."""
        self._require_configured()
        customer = fetch_customer_by_id(customer_id, database_url=self.database_url)
        if customer is None:
            raise ValueError(f"Customer {customer_id} not found in SQLite CRM.")

        drivers_text = "; ".join(top_drivers or []) or "Behavioral & financial eligibility"
        deal_desc = (
            f"FinSight AI Copilot Qualified Lead ({customer.customer_id})\n"
            f"Conversion Likelihood: {conversion_probability_pct}%\n"
            f"Key Drivers: {drivers_text}\n"
            f"Compliance Status: {compliance_status}"
        )
        if compliance_status.upper() == "BLOCKED":
            note_body = (
                f"[FinSight AI RM Copilot] Outreach SUPPRESSED (BLOCKED)\n"
                f"Product: {recommended_product} | Propensity: {conversion_probability_pct}%\n"
                f"Reason: {compliance_notes or 'DND / No WhatsApp Opt-In'}\n"
                f"Recommended Channel: {customer.preferred_channel}"
            )
        else:
            note_body = (
                f"[FinSight AI RM Copilot] Qualified Lead & WhatsApp Draft ({compliance_status})\n"
                f"Product: {recommended_product} | Propensity: {conversion_probability_pct}%\n"
                f"Drivers: {drivers_text}\n\nApproved Outreach Copy:\n{outreach_message}"
            )

        with self._client() as client:
            contact_id = self._upsert_hubspot_contact(client, customer)
            pipeline_id, stage_id = self._resolve_deal_stage(client)

            deal_resp = client.post(
                "/crm/v3/objects/deals",
                json={
                    "properties": {
                        "dealname": f"{customer.full_name} - {recommended_product}",
                        "amount": str(int(offer_amount)) if offer_amount else "0",
                        "pipeline": pipeline_id,
                        "dealstage": stage_id,
                        "description": deal_desc,
                    },
                    "associations": [_assoc(contact_id, ASSOC_DEAL_TO_CONTACT)],
                },
            )
            self._raise_for_hubspot_status(deal_resp, "create deal")
            deal_id = str(deal_resp.json()["id"])

            note_resp = client.post(
                "/crm/v3/objects/notes",
                json={
                    "properties": {"hs_note_body": note_body, "hs_timestamp": datetime.now(timezone.utc).isoformat()},
                    "associations": [_assoc(contact_id, ASSOC_NOTE_TO_CONTACT), _assoc(deal_id, ASSOC_NOTE_TO_DEAL)],
                },
            )
            self._raise_for_hubspot_status(note_resp, "create note")
            note_id = str(note_resp.json()["id"])

        audit_id = f"AUD-{uuid.uuid4().hex[:10]}"
        result = {
            "provider": self.provider,
            "status": "SUCCESS",
            "customer_id": customer_id,
            "customer_name": customer.full_name,
            "contact_id": contact_id,
            "deal_id": deal_id,
            "note_id": note_id,
            "compliance_status": compliance_status,
            "audit_id": audit_id,
        }
        record_crm_audit(
            audit_id=audit_id, provider=self.provider, direction="outbound",
            action="push_lead_and_outreach", customer_id=customer_id, external_id=deal_id,
            status="SUCCESS", details_json=json.dumps(result), database_url=self.database_url,
        )
        return result

    def seed_anchor_contacts(self, limit: int = 8) -> dict[str, Any]:
        """Push initial anchor banking customers and RM notes into HubSpot."""
        self._require_configured()
        customers = fetch_customers(order_by="customer_id ASC", limit=limit, database_url=self.database_url)
        note_map = fetch_notes_by_customer_ids([c.customer_id for c in customers], database_url=self.database_url)

        seeded: list[dict[str, str]] = []
        with self._client() as client:
            for cust in customers:
                contact_id = self._upsert_hubspot_contact(client, cust)
                notes = note_map.get(cust.customer_id) or []
                if notes:
                    latest = notes[0]
                    client.post(
                        "/crm/v3/objects/notes",
                        json={
                            "properties": {
                                "hs_note_body": (
                                    f"[{latest.life_event_tag}] {latest.summary} "
                                    f"(Opt-in: {cust.whatsapp_opt_in}, DND: {cust.dnd_registered})"
                                ),
                                "hs_timestamp": datetime.now(timezone.utc).isoformat(),
                            },
                            "associations": [_assoc(contact_id, ASSOC_NOTE_TO_CONTACT)],
                        },
                    )
                seeded.append({"customer_id": cust.customer_id, "contact_id": contact_id})

        audit_id = f"AUD-{uuid.uuid4().hex[:10]}"
        summary = {"provider": self.provider, "seeded_count": len(seeded), "contacts": seeded, "audit_id": audit_id}
        record_crm_audit(
            audit_id=audit_id, provider=self.provider, direction="outbound",
            action="seed_anchor_contacts", customer_id=None, external_id=None,
            status="SUCCESS", details_json=json.dumps(summary), database_url=self.database_url,
        )
        return summary
