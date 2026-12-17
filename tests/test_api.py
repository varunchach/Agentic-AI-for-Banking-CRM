"""FastAPI endpoint and session persistence tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.agent.graph import BankingCRMAgent
from src.api.main import app, set_agent
from tests.test_tools_and_agent import DeterministicFakeCRMChatModel


def test_health_ui_and_customers_endpoints(seeded_app):
    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "FinSight RM Copilot" in r_ui.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["customers_count"] == 75
        assert h["openai_configured"] is False

        r_prompts = client.get("/api/demo-prompts")
        assert r_prompts.status_code == 200
        assert len(r_prompts.json()["prompts"]) == 4

        r_custs = client.get("/api/customers?tier=Platinum")
        assert r_custs.status_code == 200
        assert r_custs.json()["count"] >= 10

        r_detail = client.get("/api/customers/CUST-1001")
        assert r_detail.status_code == 200
        assert r_detail.json()["customer"]["full_name"] == "Priya Sharma"


def test_chat_requires_openai_key_when_placeholder(seeded_app):
    with TestClient(app) as client:
        resp = client.post("/api/chat", json={"message": "Find personal loan leads"})
        assert resp.status_code == 503
        assert "OPENAI_API_KEY" in resp.json()["detail"]


def test_chat_session_persistence_with_injected_agent(seeded_app, isolated_env):
    fake_agent = BankingCRMAgent(
        llm=DeterministicFakeCRMChatModel(),
        checkpoint_db_path=str(isolated_env["ckpt_path"]),
    )
    set_agent(fake_agent)

    with TestClient(app) as client:
        r1 = client.post("/api/chat", json={"message": "Find high-value customers for personal loan"})
        assert r1.status_code == 200
        d1 = r1.json()
        sid = d1["session_id"]
        assert len(d1["leads"]) == 2

        r2 = client.post(
            "/api/chat",
            json={"session_id": sid, "message": "Exclude DND and make tone formal"},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["working_context"]["shortlisted_customer_ids"] == ["CUST-1001"]

        r_sess = client.get(f"/api/sessions/{sid}")
        assert r_sess.status_code == 200
        assert len(r_sess.json()["turns"]) == 2

        r_del = client.delete(f"/api/sessions/{sid}")
        assert r_del.status_code == 200
