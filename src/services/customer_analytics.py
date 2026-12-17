"""Customer 6-month transaction aggregation and liquidity/spend analytics."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from pydantic import BaseModel

from src.data.models import Customer, Transaction


class NotableTransaction(BaseModel):
    tx_date: str
    amount: float
    tx_type: str
    category: str
    merchant: str


class CustomerAnalytics(BaseModel):
    customer_id: str
    total_inflow_6m: float
    total_outflow_6m: float
    net_surplus_6m: float
    big_ticket_spend_90d: float
    top_spend_categories: list[str]
    balance_trend_pct: float
    dti_ratio: float
    travel_dining_spend_90d: float
    notable_recent_transactions: list[NotableTransaction]


BIG_TICKET_CATEGORIES = {"Home Renovation", "Medical", "Education", "Travel", "Business Expense"}


def compute_customer_analytics(
    customer: Customer,
    transactions: list[Transaction],
    reference_date: date | None = None,
) -> CustomerAnalytics:
    """Aggregate 6-month cash flows, 90-day big-ticket spends, and DTI metrics."""
    ref = reference_date or date.today()
    cutoff_90 = ref - timedelta(days=90)
    cutoff_180 = ref - timedelta(days=180)

    total_inflow = 0.0
    total_outflow = 0.0
    big_ticket_90 = 0.0
    travel_dining_90 = 0.0
    category_totals: dict[str, float] = defaultdict(float)

    recent_net = 0.0
    older_net = 0.0

    for tx in transactions:
        if tx.tx_date < cutoff_180:
            continue
        if tx.tx_type == "CREDIT":
            total_inflow += tx.amount
            if tx.tx_date >= cutoff_90:
                recent_net += tx.amount
            else:
                older_net += tx.amount
        else:
            total_outflow += tx.amount
            category_totals[tx.category] += tx.amount
            if tx.tx_date >= cutoff_90:
                recent_net -= tx.amount
                if tx.category in BIG_TICKET_CATEGORIES and tx.amount >= 50000:
                    big_ticket_90 += tx.amount
                if tx.category in {"Travel", "Dining"}:
                    travel_dining_90 += tx.amount
            else:
                older_net -= tx.amount

    sorted_cats = sorted(category_totals.items(), key=lambda item: item[1], reverse=True)
    top_categories = [cat for cat, _ in sorted_cats[:3]]

    denom = max(abs(older_net), customer.monthly_income * 0.5, 1.0)
    balance_trend_pct = round(((recent_net - older_net) / denom) * 100.0, 2)
    balance_trend_pct = max(-45.0, min(45.0, balance_trend_pct))

    dti_ratio = round(
        customer.existing_emi_monthly / max(customer.monthly_income, 1.0),
        3,
    )

    notable_sorted = sorted(
        [t for t in transactions if t.tx_date >= cutoff_90],
        key=lambda t: t.amount,
        reverse=True,
    )[:4]
    notable = [
        NotableTransaction(
            tx_date=t.tx_date.isoformat(),
            amount=round(t.amount, 2),
            tx_type=t.tx_type,
            category=t.category,
            merchant=t.merchant,
        )
        for t in notable_sorted
    ]

    return CustomerAnalytics(
        customer_id=customer.customer_id,
        total_inflow_6m=round(total_inflow, 2),
        total_outflow_6m=round(total_outflow, 2),
        net_surplus_6m=round(total_inflow - total_outflow, 2),
        big_ticket_spend_90d=round(big_ticket_90, 2),
        top_spend_categories=top_categories,
        balance_trend_pct=balance_trend_pct,
        dti_ratio=dti_ratio,
        travel_dining_spend_90d=round(travel_dining_90, 2),
        notable_recent_transactions=notable,
    )
