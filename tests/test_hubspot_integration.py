"""Offline integration tests for bi-directional HubSpot CRM v3 connector, tools, and API."""

from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

from src.api.main import app
from src.data.database import (
    fetch_crm_audit_logs,
    fetch_customer_by_id,
    fetch_notes_by_customer_ids,
    get_crm_contact_link,
)
from src.integrations.hubspot import HubSpotCRMConnector
from src.tools.crm_tools import (
    log_rm_action_to_crm,
    set_crm_connector,
    sync_crm_contacts_and_notes,
)


def _build_mock_hubspot_transport(captured_requests: list[dict]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured_requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "auth": request.headers.get("authorization", ""),
                "body": body,
            }
        )

        if request.method == "GET" and request.url.path == "/crm/v3/objects/contacts":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "501",
                            "properties": {
                                "firstname": "Nikhil",
                                "lastname": "Bhatia",
                                "email": "nikhil@example.com",
                                "phone": "+919820012345",
                                "city": "Bengaluru",
                                "jobtitle": "VP Engineering",
                                "company": "CloudScale Systems",
                                "annualrevenue": "4200000",
                            },
                        }
                    ]
                },
            )

        if request.method == "GET" and request.url.path == "/crm/v3/objects/notes":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "9001",
                            "properties": {
                                "hs_note_body": "Looking for quick liquidity for home interior renovation next month.",
                                "hs_timestamp": "2026-12-15T10:00:00Z",
                            },
                            "associations": {"contacts": {"results": [{"id": "501"}]}},
                        }
                    ]
                },
            )

        if request.method == "POST" and request.url.path == "/crm/v3/objects/contacts/search":
            return httpx.Response(200, json={"results": []})

        if request.method == "POST" and request.url.path == "/crm/v3/objects/contacts":
            return httpx.Response(201, json={"id": "701", "properties": body.get("properties", {})})

        if request.method == "PATCH" and request.url.path.startswith("/crm/v3/objects/contacts/"):
            cid = request.url.path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"id": cid, "properties": body.get("properties", {})})

        if request.method == "POST" and request.url.path == "/crm/v3/objects/deals":
            return httpx.Response(201, json={"id": "8801", "properties": body.get("properties", {})})

        if request.method == "POST" and request.url.path == "/crm/v3/objects/notes":
            return httpx.Response(201, json={"id": "9901", "properties": body.get("properties", {})})

        if request.method == "GET" and request.url.path == "/crm/v3/pipelines/deals":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "default",
                            "stages": [
                                {"id": "4860619510", "displayOrder": 0, "metadata": {"isClosed": "false"}}
                            ],
                        }
                    ]
                },
            )

        return httpx.Response(404, json={"message": "Unhandled mock route"})

    return httpx.MockTransport(handler)


def test_hubspot_inbound_sync_and_outbound_push(seeded_app):
    captured: list[dict] = []
    connector = HubSpotCRMConnector(
        access_token="pat-na1-test-token",
        transport=_build_mock_hubspot_transport(captured),
    )

    conn_check = connector.check_connection()
    assert conn_check["connected"] is True

    # 1. Inbound Sync imports Nikhil Bhatia + Note into SQLite
    sync_res = connector.sync_contacts_and_notes(limit=25)
    assert sync_res["imported_contacts"] == 1
    assert sync_res["imported_notes"] == 1
    assert "CUST-HS-501" in sync_res["synced_customer_ids"]

    synced_cust = fetch_customer_by_id("CUST-HS-501")
    assert synced_cust is not None
    assert synced_cust.full_name == "Nikhil Bhatia"
    assert synced_cust.monthly_income == 350000.0
    assert synced_cust.phone_masked == "+91-9XXXX-XX345"

    notes = fetch_notes_by_customer_ids(["CUST-HS-501"])["CUST-HS-501"]
    assert len(notes) == 1
    assert notes[0].life_event_tag == "Home Renovation"

    # 2. Outbound Push creates Contact -> Deal -> Note with associations
    push_res = connector.push_lead_and_outreach(
        customer_id="CUST-1001",
        recommended_product="Personal Loan",
        offer_amount=2500000,
        conversion_probability_pct=88,
        top_drivers=["Home Renovation spend", "Strong DTI headroom"],
        outreach_message="Hi Priya, pre-qualified offer. Reply STOP to opt out.",
        compliance_status="PASS",
    )
    assert push_res["contact_id"] == "701"
    assert push_res["deal_id"] == "8801"
    assert push_res["note_id"] == "9901"

    link = get_crm_contact_link("CUST-1001")
    assert link is not None and link.external_contact_id == "701"

    deal_req = [r for r in captured if r["path"] == "/crm/v3/objects/deals"][0]
    assert deal_req["auth"] == "Bearer pat-na1-test-token"
    assert deal_req["body"]["properties"]["dealstage"] == "4860619510"
    assert deal_req["body"]["associations"][0]["to"]["id"] == "701"

    note_req = [r for r in captured if r["method"] == "POST" and r["path"] == "/crm/v3/objects/notes"][0]
    assert len(note_req["body"]["associations"]) == 2

    # 3. Blocked DND push logs suppression cleanly
    dnd_push = connector.push_lead_and_outreach(
        customer_id="CUST-1004",
        recommended_product="Personal Loan",
        conversion_probability_pct=84,
        compliance_status="BLOCKED",
        compliance_notes="Customer is registered on DND",
    )
    assert dnd_push["status"] == "SUCCESS"
    last_note_body = [r for r in captured if r["path"] == "/crm/v3/objects/notes"][-1]["body"]["properties"]["hs_note_body"]
    assert "SUPPRESSED (BLOCKED)" in last_note_body

    audits = fetch_crm_audit_logs(limit=10)
    assert len(audits) == 3


def test_hubspot_tools_and_api_endpoints(seeded_app):
    # Placeholder token returns 503 on mutating endpoints and clean status on GET
    with TestClient(app) as client:
        r_status = client.get("/api/crm/status")
        assert r_status.status_code == 200
        assert r_status.json()["configured"] is False

        r_sync_503 = client.post("/api/crm/sync")
        assert r_sync_503.status_code == 503
        assert "HUBSPOT_ACCESS_TOKEN" in r_sync_503.json()["detail"]

        r_push_503 = client.post(
            "/api/crm/push-lead",
            json={"customer_id": "CUST-1001", "recommended_product": "Personal Loan"},
        )
        assert r_push_503.status_code == 503

    # Inject mock-transport connector for live tool + endpoint verification
    captured: list[dict] = []
    set_crm_connector(
        HubSpotCRMConnector(
            access_token="pat-na1-live-mock",
            transport=_build_mock_hubspot_transport(captured),
        )
    )

    tool_sync = json.loads(sync_crm_contacts_and_notes.invoke({"limit": 10}))
    assert tool_sync["imported_contacts"] == 1

    tool_push = json.loads(
        log_rm_action_to_crm.invoke(
            {
                "customer_id": "CUST-1001",
                "recommended_product": "Personal Loan",
                "offer_amount": 3000000,
                "conversion_probability_pct": 89,
                "top_drivers": ["Home Renovation"],
                "outreach_message": "Hi Priya, pre-qualified offer. Reply STOP to opt out.",
                "compliance_status": "PASS",
            }
        )
    )
    assert tool_push["deal_id"] == "8801"

    with TestClient(app) as client:
        r_status_ok = client.get("/api/crm/status")
        assert r_status_ok.status_code == 200
        assert r_status_ok.json()["connected"] is True

        r_seed = client.post("/api/crm/seed-hubspot?limit=3")
        assert r_seed.status_code == 200
        assert r_seed.json()["seeded_count"] == 3

        r_audit = client.get("/api/crm/audit")
        assert r_audit.status_code == 200
        assert r_audit.json()["count"] >= 3
