"""Unit tests for SQLite seeding, segmentation, ML scoring, vector KB, products, and compliance."""

from __future__ import annotations

from src.data.database import (
    fetch_customer_by_id,
    fetch_notes_by_customer_ids,
    fetch_transactions_by_customer_ids,
)
from src.services.compliance import validate_outreach
from src.services.customer_analytics import compute_customer_analytics
from src.services.product_engine import recommend_products
from src.services.segmentation import evaluate_customer_value
from src.tools.crm_tools import get_conversion_service, get_vector_store


def test_seed_and_ml_model_training(seeded_app):
    stats = seeded_app["seed_stats"]
    assert stats["customers"] == 75
    assert stats["transactions"] > 1200
    assert stats["notes"] >= 75
    assert stats["historical_outcomes"] == 300
    assert seeded_app["kb_chunks"] >= 8

    ml_metrics = seeded_app["ml_metrics"]
    assert ml_metrics["roc_auc"] >= 0.75
    assert ml_metrics["accuracy"] >= 0.70


def test_segmentation_and_conversion_differentiation(seeded_app):
    service = get_conversion_service()
    priya = fetch_customer_by_id("CUST-1001")
    arjun = fetch_customer_by_id("CUST-1005")
    assert priya is not None and arjun is not None

    tx_map = fetch_transactions_by_customer_ids(["CUST-1001", "CUST-1005"])
    note_map = fetch_notes_by_customer_ids(["CUST-1001", "CUST-1005"])

    priya_ana = compute_customer_analytics(priya, tx_map["CUST-1001"])
    priya_val = evaluate_customer_value(priya, priya_ana)
    priya_pl = service.predict(priya, priya_ana, note_map["CUST-1001"], target_product="personal_loan")

    arjun_ana = compute_customer_analytics(arjun, tx_map["CUST-1005"])
    arjun_val = evaluate_customer_value(arjun, arjun_ana)
    arjun_pl = service.predict(arjun, arjun_ana, note_map["CUST-1005"], target_product="personal_loan")
    arjun_wealth = service.predict(arjun, arjun_ana, note_map["CUST-1005"], target_product="wealth_management")

    assert priya_val.tier == "Platinum"
    assert priya_val.is_high_value is True
    assert priya_pl.probability >= 0.70
    assert len(priya_pl.top_drivers) >= 2

    # Arjun (idle cash, FD maturity) should score significantly higher on wealth than personal loan
    assert arjun_val.tier == "Platinum"
    assert arjun_wealth.probability > arjun_pl.probability
    assert arjun_wealth.probability >= 0.75

    priya_recs = recommend_products(priya, priya_ana, priya_val, priya_pl, target_product="personal_loan")
    assert priya_recs[0].product_code == "personal_loan"
    assert priya_recs[0].max_offer_amount is not None and priya_recs[0].max_offer_amount >= 1_000_000

    arjun_recs = recommend_products(arjun, arjun_ana, arjun_val, arjun_wealth, target_product="wealth_management")
    assert arjun_recs[0].product_code == "wealth_management"


def test_vector_store_hybrid_search(seeded_app):
    store = get_vector_store()
    offer_hits = store.search("zero processing fee personal loan platinum", category="offer", top_k=2)
    assert len(offer_hits) >= 1
    assert any("Zero Processing Fee" in h["content"] for h in offer_hits)

    comp_hits = store.search("DND opt-in guaranteed approval CIBIL score", category="compliance", top_k=3)
    assert len(comp_hits) >= 1
    assert any("DND" in h["content"] for h in comp_hits)


def test_compliance_guardrails(seeded_app):
    priya = fetch_customer_by_id("CUST-1001")
    vikram = fetch_customer_by_id("CUST-1004")  # DND + no opt-in
    kavita = fetch_customer_by_id("CUST-1008")  # No opt-in
    assert priya and vikram and kavita

    good_msg = (
        "Hi Priya, as a valued Platinum member, you are pre-qualified for a Personal Loan up to INR 25,00,000 "
        "starting at 10.25% p.a.* with zero processing fee this month. Reply STOP to opt out."
    )
    res_good = validate_outreach(priya, good_msg, channel="WhatsApp")
    assert res_good.status == "PASS"
    assert res_good.passed is True

    res_dnd = validate_outreach(vikram, good_msg, channel="WhatsApp")
    assert res_dnd.status == "BLOCKED"
    assert res_dnd.passed is False
    assert any("DND" in v for v in res_dnd.violations)

    res_opt = validate_outreach(kavita, good_msg, channel="WhatsApp")
    assert res_opt.status == "BLOCKED"
    assert any("opted in" in v for v in res_opt.violations)

    bad_msg = (
        "Hi Priya, with your CIBIL score 808 you have guaranteed approval for a loan! Reply STOP to opt out."
    )
    res_bad = validate_outreach(priya, bad_msg, channel="WhatsApp")
    assert res_bad.status == "BLOCKED"
    assert len(res_bad.violations) >= 2

    no_footer = "Hi Priya, you are eligible for a Personal Loan starting at 10.25% p.a.* this month."
    res_warn = validate_outreach(priya, no_footer, channel="WhatsApp")
    assert res_warn.status == "WARNING"
    assert res_warn.passed is False
