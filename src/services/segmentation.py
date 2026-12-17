"""Deterministic Customer Value Segmentation Engine (Platinum / Gold / Silver)."""

from __future__ import annotations

import json

from pydantic import BaseModel

from src.data.models import Customer
from src.services.customer_analytics import CustomerAnalytics


class CustomerValueResult(BaseModel):
    customer_id: str
    full_name: str
    value_score: float
    tier: str
    is_high_value: bool
    component_breakdown: dict[str, float]


def evaluate_customer_value(
    customer: Customer,
    analytics: CustomerAnalytics | None = None,
) -> CustomerValueResult:
    """Compute a transparent 0-100 Customer Value Score and tier."""
    # Component scores normalized to [0, 100]
    aum_score = min(100.0, (customer.aum / 7_500_000.0) * 100.0)
    balance_score = min(100.0, (customer.avg_monthly_balance / 2_500_000.0) * 100.0)
    income_score = min(100.0, (customer.monthly_income / 400_000.0) * 100.0)
    tenure_score = min(100.0, (customer.relationship_tenure_months / 96.0) * 100.0)

    products = json.loads(customer.existing_products_json or "[]")
    product_score = min(100.0, (len(products) / 4.0) * 100.0)

    weighted_score = (
        0.35 * aum_score
        + 0.25 * balance_score
        + 0.20 * income_score
        + 0.10 * tenure_score
        + 0.10 * product_score
    )
    value_score = round(weighted_score, 2)

    if value_score >= 75.0:
        tier = "Platinum"
    elif value_score >= 55.0:
        tier = "Gold"
    else:
        tier = "Silver"

    return CustomerValueResult(
        customer_id=customer.customer_id,
        full_name=customer.full_name,
        value_score=value_score,
        tier=tier,
        is_high_value=tier in {"Platinum", "Gold"},
        component_breakdown={
            "aum_35pct": round(aum_score, 1),
            "balance_25pct": round(balance_score, 1),
            "income_20pct": round(income_score, 1),
            "tenure_10pct": round(tenure_score, 1),
            "product_depth_10pct": round(product_score, 1),
        },
    )
