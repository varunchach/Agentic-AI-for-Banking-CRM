"""Deterministic Product Eligibility, Offer Pricing, and Cross-Sell Recommendation Engine."""

from __future__ import annotations

import json

from pydantic import BaseModel

from src.data.models import Customer
from src.services.conversion_model import ConversionPrediction
from src.services.customer_analytics import CustomerAnalytics
from src.services.segmentation import CustomerValueResult


class ProductRecommendation(BaseModel):
    product_code: str
    product_name: str
    eligible: bool
    fit_score: float
    max_offer_amount: float | None = None
    indicative_apr: str | None = None
    tenure_options: str | None = None
    monthly_promo: str | None = None
    rationale: str


def _personal_loan_apr(tier: str, credit_score: int) -> str:
    if tier == "Platinum":
        return "10.25% p.a.*" if credit_score >= 780 else "10.75% p.a.*"
    if tier == "Gold":
        return "11.15% p.a.*" if credit_score >= 760 else "11.95% p.a.*"
    return "12.95% p.a.*"


def recommend_products(
    customer: Customer,
    analytics: CustomerAnalytics,
    value_res: CustomerValueResult,
    conv_res: ConversionPrediction | None = None,
    target_product: str | None = None,
) -> list[ProductRecommendation]:
    """Evaluate eligibility and compute personalized banking offers across products."""
    products = json.loads(customer.existing_products_json or "[]")
    recs: list[ProductRecommendation] = []
    prob_boost = (conv_res.probability * 35.0) if conv_res else 15.0

    # 1. Personal Loan
    pl_eligible = (
        customer.monthly_income >= 50000
        and customer.credit_score >= 700
        and analytics.dti_ratio <= 0.55
    )
    if pl_eligible:
        headroom_factor = max(0.35, min(1.0, (0.55 - analytics.dti_ratio) / 0.40))
        raw_limit = min(4_000_000.0, customer.monthly_income * 18.0 * headroom_factor)
        max_loan = float(max(200_000, round(raw_limit / 50_000.0) * 50_000))
        apr = _personal_loan_apr(value_res.tier, customer.credit_score)
        promo = (
            "Zero Processing Fee + 24-Hour Express Disbursal (This Month)"
            if value_res.is_high_value
            else "Standard Digital Processing"
        )
        pl_fit = 55.0 + prob_boost + (10.0 if analytics.big_ticket_spend_90d >= 120000 else 0.0)
        if analytics.dti_ratio < 0.15 and customer.avg_monthly_balance >= 2_500_000:
            pl_fit -= 20.0  # Idle-cash profile may prefer Wealth over borrowing
        recs.append(
            ProductRecommendation(
                product_code="personal_loan",
                product_name="Personal Loan",
                eligible=True,
                fit_score=round(min(99.0, pl_fit), 1),
                max_offer_amount=max_loan,
                indicative_apr=apr,
                tenure_options="12 to 60 months",
                monthly_promo=promo,
                rationale=(
                    f"Pre-qualified up to INR {max_loan:,.0f} at {apr} with DTI {analytics.dti_ratio:.0%}."
                ),
            )
        )

    # 2. Pre-Approved Top-Up Loan
    if "Personal Loan" in products and customer.credit_score >= 720 and analytics.dti_ratio <= 0.50:
        topup_limit = float(
            max(150_000, min(2_000_000, round((customer.monthly_income * 10.0) / 50_000.0) * 50_000))
        )
        recs.append(
            ProductRecommendation(
                product_code="topup_loan",
                product_name="Pre-Approved Top-Up Loan",
                eligible=True,
                fit_score=round(74.0 + prob_boost * 0.5, 1),
                max_offer_amount=topup_limit,
                indicative_apr=_personal_loan_apr(value_res.tier, customer.credit_score),
                tenure_options="12 to 48 months",
                monthly_promo="Zero Documentation & Zero Processing Fee",
                rationale="Existing clean Personal Loan track record enables instant top-up consolidation.",
            )
        )

    # 3. Private Wealth Advisory & Structured FD Plus
    if customer.avg_monthly_balance >= 1_500_000 or customer.aum >= 3_500_000:
        wealth_fit = 60.0 + (28.0 if analytics.dti_ratio <= 0.22 else 8.0) + (
            10.0 if customer.avg_monthly_balance >= 2_500_000 else 0.0
        )
        recs.append(
            ProductRecommendation(
                product_code="wealth_management",
                product_name="Private Wealth Advisory & Structured FD Plus",
                eligible=True,
                fit_score=round(min(99.0, wealth_fit), 1),
                max_offer_amount=None,
                indicative_apr="Up to 7.85% p.a.* yield (Structured FD Plus)",
                tenure_options="Flexible Liquidity Sweep",
                monthly_promo="Dedicated Wealth Desk + Zero Premature Tranche Fee",
                rationale=(
                    f"High liquid balance (INR {customer.avg_monthly_balance:,.0f}) and AUM "
                    f"(INR {customer.aum:,.0f}) suited for yield optimization."
                ),
            )
        )

    # 4. Signature / Infinite Credit Card Upgrade
    if customer.monthly_income >= 120000 and customer.credit_score >= 750:
        card_fit = 58.0 + (26.0 if analytics.travel_dining_spend_90d >= 120000 else 6.0)
        if "Basic Credit Card" in products or "Credit Card" not in products:
            card_fit += 10.0
        recs.append(
            ProductRecommendation(
                product_code="credit_card_upgrade",
                product_name="Signature Travel Credit Card Upgrade",
                eligible=True,
                fit_score=round(min(98.0, card_fit), 1),
                max_offer_amount=float(round((customer.monthly_income * 3.0) / 50_000.0) * 50_000),
                indicative_apr="0% Forex Markup (Platinum) + 5X Travel Rewards",
                tenure_options="Revolving / Annual",
                monthly_promo="First-Year Annual Fee Waiver via RM Invite",
                rationale=(
                    f"90-day Travel & Dining spend of INR {analytics.travel_dining_spend_90d:,.0f} "
                    "matches premium lounge & forex benefits."
                ),
            )
        )

    if target_product:
        norm = target_product.strip().lower()
        recs.sort(key=lambda r: (r.product_code == norm, r.fit_score), reverse=True)
    else:
        recs.sort(key=lambda r: r.fit_score, reverse=True)

    return recs
