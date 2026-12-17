"""Deterministic Banking CRM data seeder (75 customers, 6m txns, RM notes, ML history)."""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta

from src.data.database import db_connection, get_table_counts
from src.data.models import HistoricalCampaignOutcome, RMInteractionNote, Transaction


def _anchor(
    cid: str,
    name: str,
    phone: str,
    age: int,
    city: str,
    occ: str,
    emp: str,
    inc: float,
    bal: float,
    aum: float,
    score: int,
    tenure: int,
    prods: list[str],
    emi: float,
    cc_util: float,
    opt_in: bool,
    dnd: bool,
    last_contact: int,
    arch: str,
    event: str,
    note: str,
    cat: str,
    merch: str,
    amt: float,
) -> dict:
    """Compact constructor for named anchor personas used across demo scenarios."""
    return {
        "customer_id": cid, "full_name": name, "phone_masked": phone, "age": age,
        "city": city, "occupation": occ, "employer_tier": emp, "monthly_income": inc,
        "avg_monthly_balance": bal, "aum": aum, "credit_score": score,
        "relationship_tenure_months": tenure, "existing_products": prods,
        "existing_emi_monthly": emi, "credit_card_utilization_pct": cc_util,
        "whatsapp_opt_in": opt_in, "dnd_registered": dnd, "preferred_language": "English",
        "preferred_channel": "WhatsApp" if (opt_in and not dnd) else ("In-Branch" if dnd else "Phone Call"),
        "rm_assigned": "Aarav Kapoor", "last_contact_days_ago": last_contact,
        "archetype": arch, "life_event": event, "note_summary": note,
        "big_ticket_category": cat, "big_ticket_merchant": merch, "big_ticket_amount": amt,
    }


ANCHOR_PROFILES = [
    _anchor(
        "CUST-1001", "Priya Sharma", "+91-98XXX-XX412", 36, "Mumbai",
        "VP Product Management", "Tier-1 Tech MNC", 340000.0, 1650000.0, 6500000.0,
        808, 78, ["Salary Account", "Platinum Debit Card", "Mutual Fund SIP"],
        32000.0, 24.0, True, False, 9, "pl_high_propensity", "Home Renovation",
        "Mentioned full kitchen & living-room renovation starting next month; wants quick liquidity without breaking long-term equity SIPs. Prefers concise WhatsApp updates.",
        "Home Renovation", "Livspace Interiors", 285000.0,
    ),
    _anchor(
        "CUST-1002", "Rahul Verma", "+91-98XXX-XX719", 43, "Bengaluru",
        "Principal Enterprise Architect", "Tier-1 Global IT", 395000.0, 1180000.0, 4800000.0,
        792, 84, ["Salary Account", "Home Loan", "Wealth Demat"],
        68000.0, 31.0, True, False, 12, "pl_high_propensity", "Child Overseas Education",
        "Discussed upcoming university tuition and housing deposit for daughter's Masters program; interested in zero-processing-fee flexible term options.",
        "Education", "Flywire Overseas Tuition", 310000.0,
    ),
    _anchor(
        "CUST-1003", "Ananya Iyer", "+91-99XXX-XX108", 39, "Chennai",
        "Senior Consultant Surgeon", "Leading Hospital Group", 420000.0, 1620000.0, 6100000.0,
        815, 92, ["Privilege Savings", "Credit Card", "Term Deposit"],
        45000.0, 28.0, True, False, 6, "pl_high_propensity", "Medical Practice Upgrade",
        "Upgrading diagnostic suite equipment this quarter; asked RM about 24-hour express disbursal options and preferential Platinum rate.",
        "Medical", "MedTech Diagnostics India", 340000.0,
    ),
    _anchor(
        "CUST-1004", "Vikram Mehta", "+91-98XXX-XX883", 46, "Delhi",
        "Managing Partner - Legal", "Tier-1 Law Firm", 480000.0, 1950000.0, 7400000.0,
        804, 102, ["Imperia Savings", "Credit Card", "Overdraft"],
        52000.0, 22.0, False, True, 14, "pl_high_propensity", "Home Renovation",
        "Enquired during branch visit about short-tenure liquidity for farmhouse remodeling. Strictly DND / no WhatsApp consent.",
        "Home Renovation", "Architectural Studio Delhi", 390000.0,
    ),
    _anchor(
        "CUST-1005", "Arjun Nair", "+91-97XXX-XX230", 44, "Mumbai",
        "Tech Founder & Angel Investor", "Private Business", 550000.0, 4200000.0, 11800000.0,
        828, 110, ["Private Savings", "Fixed Deposit", "Demat"],
        0.0, 9.0, True, False, 11, "wealth_idle_cash", "FD Maturity & Surplus Liquidity",
        "INR 25L Fixed Deposit maturing next week; holding heavy idle cash in savings account with zero borrowing appetite. Looking for tax-efficient yield.",
        "Investment/SIP", "Bluechip Mutual Fund AMC", 250000.0,
    ),
    _anchor(
        "CUST-1006", "Meera Krishnan", "+91-98XXX-XX564", 37, "Hyderabad",
        "Director of Engineering", "Tier-1 Product MNC", 360000.0, 2650000.0, 6400000.0,
        812, 72, ["Privilege Savings", "Basic Credit Card", "Mutual Fund SIP"],
        22000.0, 18.0, True, False, 8, "card_and_wealth", "International Travel",
        "Planning 3-week Europe family vacation next month; mentioned high forex markup on her existing basic card and idle savings surplus.",
        "Travel", "Lufthansa & Marriott Europe", 420000.0,
    ),
    _anchor(
        "CUST-1007", "Rohan Kulkarni", "+91-96XXX-XX945", 35, "Pune",
        "Senior Engineering Manager", "Tier-1 Tech MNC", 215000.0, 780000.0, 2450000.0,
        778, 58, ["Salary Account", "Personal Loan", "Credit Card"],
        36000.0, 34.0, True, False, 15, "topup_eligible", "Family Wedding",
        "18 months of clean EMI track record on existing loan; sibling's wedding coming up next month, open to a consolidated top-up loan.",
        "Travel", "Taj Hotels Udaipur", 195000.0,
    ),
    _anchor(
        "CUST-1008", "Kavita Deshmukh", "+91-98XXX-XX301", 41, "Ahmedabad",
        "Director - Textile Exports", "Mid-Market Enterprise", 290000.0, 1120000.0, 3900000.0,
        785, 66, ["Current Plus", "Savings Account", "Credit Card"],
        35000.0, 29.0, False, False, 10, "pl_high_propensity", "Working Capital Bridge",
        "Needs seasonal bridge liquidity for showroom expansion; has NOT opted into WhatsApp marketing yet—prefers direct RM phone call.",
        "Business Expense", "Gujarat Commercial Interiors", 240000.0,
    ),
]

FIRST_NAMES = [
    "Aditya", "Neha", "Siddharth", "Pooja", "Karthik", "Divya", "Nikhil", "Sneha",
    "Varun", "Ishita", "Manish", "Shreya", "Gaurav", "Ritu", "Abhishek", "Tanvi",
    "Deepak", "Nandini", "Saurabh", "Aishwarya", "Pranav", "Megha", "Harsh", "Komal",
    "Rajesh", "Swati", "Vivek", "Pallavi", "Tarun", "Anjali", "Kunal", "Bhavna",
]
LAST_NAMES = [
    "Patel", "Gupta", "Reddy", "Joshi", "Malhotra", "Bhat", "Chopra", "Bansal",
    "Menon", "Saxena", "Chatterjee", "Agarwal", "Rao", "Kapoor", "Sinha", "Tiwari",
]
CITIES = ["Mumbai", "Bengaluru", "Delhi", "Pune", "Hyderabad", "Chennai", "Ahmedabad", "Kolkata"]

OCCUPATIONS = {
    "pl_high_propensity": [("Senior Product Manager", "Tier-1 Tech MNC"), ("Associate Director - Finance", "Global Consulting"), ("Orthopedic Specialist", "Private Healthcare")],
    "wealth_idle_cash": [("Managing Director", "Private Enterprise"), ("Senior Partner", "Advisory Firm"), ("Independent Investor", "Family Office")],
    "card_and_wealth": [("VP Strategy", "Fortune 500 MNC"), ("Head of Design", "Global Tech"), ("Aviation Consultant", "Private Aviation")],
    "topup_eligible": [("Lead Systems Architect", "Tier-1 IT Services"), ("Regional Sales Head", "FMCG MNC"), ("Chartered Accountant", "Independent Practice")],
    "silver_or_ineligible": [("Operations Executive", "Mid-Market Firm"), ("Retail Store Manager", "Retail Chain"), ("Junior Analyst", "IT Services")],
}

LIFE_EVENT_NOTES = {
    "Home Renovation": ("Home Renovation", "Shared plans for apartment remodeling over the next 60 days; prefers flexible EMI tenure.", "Home Renovation", "Livspace / HomeLane"),
    "Child Overseas Education": ("Child Overseas Education", "Enquired about upcoming semester fee & living expenses remittance.", "Education", "University Fee Portal"),
    "Medical": ("Planned Medical Procedure", "Asked about quick liquidity options to cover upcoming surgical expenses.", "Medical", "Apollo Specialty Hospital"),
    "Family Wedding": ("Family Wedding", "Mentioned family wedding preparations next month; exploring personal credit.", "Travel", "Royal Heritage Venues"),
    "FD Maturity & Surplus Liquidity": ("FD Maturity & Surplus Liquidity", "Large FD maturing soon; holding idle savings balance and seeking higher post-tax yield.", "Investment/SIP", "HDFC / ICICI AMC"),
    "International Travel": ("International Travel", "Frequent international travel; discussed lounge access and zero-forex card upgrades.", "Travel", "Emirates & Hilton"),
}


def _generate_synthetic_customers(rng: random.Random) -> list[dict]:
    profiles = list(ANCHOR_PROFILES)
    used_names = {p["full_name"] for p in profiles}
    archetypes = (
        ["pl_high_propensity"] * 17
        + ["wealth_idle_cash"] * 11
        + ["card_and_wealth"] * 6
        + ["topup_eligible"] * 10
        + ["silver_or_ineligible"] * 23
    )
    rng.shuffle(archetypes)

    for idx, arch in enumerate(archetypes, start=9):
        while (full_name := f"{rng.choice(FIRST_NAMES).capitalize()} {rng.choice(LAST_NAMES)}") in used_names:
            pass
        used_names.add(full_name)

        occ, emp = rng.choice(OCCUPATIONS[arch])
        phone = f"+91-9{rng.randint(6, 9)}XXX-XX{rng.randint(100, 999)}"
        city = rng.choice(CITIES)
        age = rng.randint(27, 56)

        if arch == "pl_high_propensity":
            inc, bal, aum = round(rng.uniform(165e3, 410e3), -3), round(rng.uniform(650e3, 1850e3), -4), round(rng.uniform(2200e3, 6800e3), -4)
            score, tenure, emi, cc = rng.randint(748, 825), rng.randint(36, 108), round(inc * rng.uniform(0.08, 0.22), -3), round(rng.uniform(18, 38), 1)
            prods = rng.sample(["Salary Account", "Privilege Savings", "Credit Card", "Mutual Fund SIP", "Demat"], k=3)
            opt_in, dnd, contact = idx not in (14, 29), idx == 21, rng.randint(4, 22)
            event, note, cat, merch = LIFE_EVENT_NOTES[rng.choice(["Home Renovation", "Child Overseas Education", "Medical", "Family Wedding"])]
            amt = round(rng.uniform(160e3, 360e3), -3)
        elif arch == "wealth_idle_cash":
            inc, bal, aum = round(rng.uniform(260e3, 580e3), -3), round(rng.uniform(1900e3, 5200e3), -4), round(rng.uniform(4800e3, 14500e3), -4)
            score, tenure, emi, cc = rng.randint(770, 845), rng.randint(48, 132), round(inc * rng.uniform(0.0, 0.08), -3), round(rng.uniform(5, 18), 1)
            prods, opt_in, dnd, contact = ["Private Savings", "Fixed Deposit", "Demat", "Mutual Fund SIP"], True, False, rng.randint(7, 25)
            event, note, cat, merch = LIFE_EVENT_NOTES["FD Maturity & Surplus Liquidity"]
            amt = round(rng.uniform(200e3, 450e3), -3)
        elif arch == "card_and_wealth":
            inc, bal, aum = round(rng.uniform(210e3, 450e3), -3), round(rng.uniform(1500e3, 3100e3), -4), round(rng.uniform(3800e3, 8500e3), -4)
            score, tenure, emi, cc = rng.randint(765, 835), rng.randint(42, 96), round(inc * rng.uniform(0.05, 0.16), -3), round(rng.uniform(12, 29), 1)
            prods, opt_in, dnd, contact = ["Privilege Savings", "Basic Credit Card", "Mutual Fund SIP"], True, False, rng.randint(6, 20)
            event, note, cat, merch = LIFE_EVENT_NOTES["International Travel"]
            amt = round(rng.uniform(220e3, 420e3), -3)
        elif arch == "topup_eligible":
            inc, bal, aum = round(rng.uniform(140e3, 280e3), -3), round(rng.uniform(520e3, 1300e3), -4), round(rng.uniform(1800e3, 4200e3), -4)
            score, tenure, emi, cc = rng.randint(735, 805), rng.randint(30, 84), round(inc * rng.uniform(0.15, 0.28), -3), round(rng.uniform(20, 42), 1)
            prods, opt_in, dnd, contact = ["Salary Account", "Personal Loan", "Credit Card"], idx != 42, False, rng.randint(8, 28)
            event, note, cat, merch = LIFE_EVENT_NOTES[rng.choice(["Home Renovation", "Family Wedding"])]
            amt = round(rng.uniform(120e3, 240e3), -3)
        else:
            inc, bal, aum = round(rng.uniform(42e3, 115e3), -3), round(rng.uniform(55e3, 320e3), -3), round(rng.uniform(150e3, 950e3), -3)
            score, tenure, emi, cc = rng.randint(625, 735), rng.randint(6, 42), round(inc * rng.uniform(0.32, 0.58), -3), round(rng.uniform(45, 88), 1)
            prods = rng.sample(["Savings Account", "Debit Card", "Credit Card"], k=2)
            opt_in, dnd, contact = rng.random() > 0.25, rng.random() < 0.2, rng.randint(25, 95)
            event, note = "None", "Routine quarterly check-in; high existing EMI commitments and moderate liquidity."
            cat, merch, amt = "Dining", "City Dining & Retail", round(rng.uniform(12e3, 35e3), -3)

        profiles.append(
            _anchor(
                f"CUST-{1000 + idx}", full_name, phone, age, city, occ, emp,
                inc, bal, aum, score, tenure, prods, emi, cc,
                opt_in, dnd, contact, arch, event, note, cat, merch, amt,
            )
        )
    return profiles


def _generate_transactions(profile: dict, today: date, rng: random.Random, start_id: int) -> tuple[list[Transaction], int]:
    txs: list[Transaction] = []
    cid, inc, emi, arch = profile["customer_id"], profile["monthly_income"], profile["existing_emi_monthly"], profile["archetype"]
    n = start_id

    for m in range(6):
        n += 1
        txs.append(Transaction(
            tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=m * 30 + rng.randint(1, 4)),
            amount=round(inc * rng.uniform(0.98, 1.03), 2), tx_type="CREDIT", category="Salary",
            merchant=profile["employer_tier"], description=f"Monthly income credit - {profile['occupation']}",
        ))
        if emi > 0:
            n += 1
            txs.append(Transaction(
                tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=m * 30 + rng.randint(5, 9)),
                amount=emi, tx_type="DEBIT", category="EMI",
                merchant="Bank Loan Auto-Debit", description="Scheduled monthly EMI debit",
            ))
        n += 1
        rcat = rng.choice(["Dining", "Credit Card Payment", "Electronics", "Rent"])
        txs.append(Transaction(
            tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=m * 30 + rng.randint(10, 22)),
            amount=round(inc * rng.uniform(0.08, 0.18), 2), tx_type="DEBIT", category=rcat,
            merchant=f"{profile['city']} Merchant Hub", description=f"Monthly {rcat.lower()} spend",
        ))
        if arch in ("wealth_idle_cash", "card_and_wealth") and m in (1, 2):
            n += 1
            txs.append(Transaction(
                tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=m * 28 + 3),
                amount=round(inc * rng.uniform(0.6, 1.1), 2), tx_type="CREDIT", category="Investment/SIP",
                merchant="Treasury / Bonus Payout", description="Surplus liquidity inflow / dividend credit",
            ))

    big_amt = profile["big_ticket_amount"]
    if arch in ("pl_high_propensity", "topup_eligible", "card_and_wealth"):
        for idx, frac in enumerate((0.62, 0.38)):
            n += 1
            txs.append(Transaction(
                tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=rng.randint(5, 58) + idx * 12),
                amount=round(big_amt * frac, 2), tx_type="DEBIT", category=profile["big_ticket_category"],
                merchant=profile["big_ticket_merchant"], description=f"High-value {profile['big_ticket_category']} transaction",
            ))
    elif arch == "wealth_idle_cash":
        n += 1
        txs.append(Transaction(
            tx_id=f"TX-{n:06d}", customer_id=cid, tx_date=today - timedelta(days=rng.randint(7, 35)),
            amount=round(big_amt, 2), tx_type="CREDIT", category="Investment/SIP",
            merchant="Maturing Term Deposit Credit", description="Term deposit maturity credit to savings",
        ))
    return txs, n


def _generate_historical_outcomes(rng: random.Random, count: int = 300) -> list[HistoricalCampaignOutcome]:
    rows: list[HistoricalCampaignOutcome] = []
    for i in range(1, count + 1):
        inc = round(rng.uniform(45e3, 480e3), -3)
        bal = round(inc * rng.uniform(1.2, 6.5), -3)
        aum = round(bal * rng.uniform(1.5, 4.5), -3)
        score, tenure = rng.randint(610, 845), rng.randint(6, 120)
        dti, cc_util = round(rng.uniform(0.04, 0.62), 3), round(rng.uniform(5.0, 85.0), 1)
        big_ticket = round(rng.choice([0.0, rng.uniform(80e3, 420e3)]), -3)
        bal_trend = round(rng.uniform(-25.0, 28.0), 2)
        has_event = 1 if (big_ticket > 120000 and rng.random() > 0.2) or rng.random() > 0.65 else 0
        last_contact, prod_cnt = rng.randint(2, 90), rng.randint(1, 5)

        # Ground-truth logistic process so the ML model learns authentic banking signals
        logit = (
            -1.45 + 0.009 * (score - 720) + 0.35 * (inc / 100000.0) + 0.45 * (big_ticket / 100000.0)
            + 1.35 * has_event - 3.4 * max(0.0, dti - 0.25) - 0.015 * max(0, last_contact - 20)
            + 0.012 * (tenure / 12.0) - 0.008 * max(0.0, bal_trend - 10.0) + rng.gauss(0.0, 0.55)
        )
        prob = 0.04 if (score < 680 or dti > 0.56) else 1.0 / (1.0 + math.exp(-logit))
        rows.append(HistoricalCampaignOutcome(
            record_id=f"HIST-{i:04d}", monthly_income=inc, avg_monthly_balance=bal, aum=aum,
            credit_score=score, relationship_tenure_months=tenure, dti_ratio=dti,
            credit_card_utilization_pct=cc_util, big_ticket_spend_90d=big_ticket,
            balance_trend_pct=bal_trend, has_life_event_signal=has_event,
            last_contact_days_ago=last_contact, existing_product_count=prod_cnt,
            converted_personal_loan=1 if rng.random() < prob else 0,
        ))
    return rows


def seed_database_if_empty(database_url: str | None = None, force: bool = False) -> dict[str, int]:
    """Populate SQLite with deterministic banking CRM data if empty (or forced)."""
    counts = get_table_counts(database_url)
    if counts["customers"] > 0 and not force:
        return {k: counts[k] for k in ("customers", "transactions", "notes", "historical_outcomes")}

    rng = random.Random(42)
    today = date.today()
    profiles = _generate_synthetic_customers(rng)
    tx_n = note_n = 0
    all_txs: list[Transaction] = []
    all_notes: list[RMInteractionNote] = []

    for p in profiles:
        txs, tx_n = _generate_transactions(p, today, rng, tx_n)
        all_txs.extend(txs)
        note_n += 1
        all_notes.append(RMInteractionNote(
            note_id=f"NOTE-{note_n:05d}", customer_id=p["customer_id"],
            note_date=today - timedelta(days=p["last_contact_days_ago"]),
            channel=p["preferred_channel"], summary=p["note_summary"],
            life_event_tag=p["life_event"],
            sentiment="Positive" if p["archetype"] != "silver_or_ineligible" else "Neutral",
        ))
        if p["archetype"] in ("pl_high_propensity", "wealth_idle_cash", "card_and_wealth"):
            note_n += 1
            all_notes.append(RMInteractionNote(
                note_id=f"NOTE-{note_n:05d}", customer_id=p["customer_id"],
                note_date=today - timedelta(days=p["last_contact_days_ago"] + 38),
                channel="Phone Call",
                summary="Quarterly portfolio review completed; customer satisfied with digital service responsiveness.",
                life_event_tag="Portfolio Review", sentiment="Positive",
            ))

    hist_rows = _generate_historical_outcomes(rng, count=300)

    with db_connection(database_url) as conn:
        if force:
            for tbl in ("transactions", "rm_interaction_notes", "customers", "historical_campaign_outcomes"):
                conn.execute(f"DELETE FROM {tbl}")

        conn.executemany(
            """
            INSERT INTO customers (
                customer_id, full_name, phone_masked, age, city, occupation, employer_tier,
                monthly_income, avg_monthly_balance, aum, credit_score, relationship_tenure_months,
                existing_products_json, existing_emi_monthly, credit_card_utilization_pct,
                whatsapp_opt_in, dnd_registered, preferred_language, preferred_channel,
                rm_assigned, last_contact_days_ago
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    p["customer_id"], p["full_name"], p["phone_masked"], p["age"], p["city"],
                    p["occupation"], p["employer_tier"], p["monthly_income"], p["avg_monthly_balance"],
                    p["aum"], p["credit_score"], p["relationship_tenure_months"],
                    json.dumps(p["existing_products"]), p["existing_emi_monthly"],
                    p["credit_card_utilization_pct"], int(p["whatsapp_opt_in"]), int(p["dnd_registered"]),
                    p["preferred_language"], p["preferred_channel"], p["rm_assigned"], p["last_contact_days_ago"],
                )
                for p in profiles
            ],
        )
        conn.executemany(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(t.tx_id, t.customer_id, t.tx_date.isoformat(), t.amount, t.tx_type, t.category, t.merchant, t.description) for t in all_txs],
        )
        conn.executemany(
            "INSERT INTO rm_interaction_notes VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(n.note_id, n.customer_id, n.note_date.isoformat(), n.channel, n.summary, n.life_event_tag, n.sentiment) for n in all_notes],
        )
        conn.executemany(
            "INSERT INTO historical_campaign_outcomes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    h.record_id, h.monthly_income, h.avg_monthly_balance, h.aum, h.credit_score,
                    h.relationship_tenure_months, h.dti_ratio, h.credit_card_utilization_pct,
                    h.big_ticket_spend_90d, h.balance_trend_pct, h.has_life_event_signal,
                    h.last_contact_days_ago, h.existing_product_count, h.converted_personal_loan,
                )
                for h in hist_rows
            ],
        )

    return {
        "customers": len(profiles),
        "transactions": len(all_txs),
        "notes": len(all_notes),
        "historical_outcomes": len(hist_rows),
    }
