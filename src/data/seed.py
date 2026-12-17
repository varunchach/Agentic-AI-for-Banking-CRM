"""Deterministic synthetic Banking CRM data seeder (75 customers, 6m transactions, RM notes, ML history)."""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta

from src.data.database import db_connection, get_table_counts
from src.data.models import HistoricalCampaignOutcome, RMInteractionNote, Transaction

ANCHOR_PROFILES = [
    {
        "customer_id": "CUST-1001",
        "full_name": "Priya Sharma",
        "phone_masked": "+91-98XXX-XX412",
        "age": 36,
        "city": "Mumbai",
        "occupation": "VP Product Management",
        "employer_tier": "Tier-1 Tech MNC",
        "monthly_income": 340000.0,
        "avg_monthly_balance": 1650000.0,
        "aum": 6500000.0,
        "credit_score": 808,
        "relationship_tenure_months": 78,
        "existing_products": ["Salary Account", "Platinum Debit Card", "Mutual Fund SIP"],
        "existing_emi_monthly": 32000.0,
        "credit_card_utilization_pct": 24.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 9,
        "archetype": "pl_high_propensity",
        "life_event": "Home Renovation",
        "note_summary": "Mentioned full kitchen & living-room renovation starting next month; wants quick liquidity without breaking long-term equity SIPs. Prefers concise WhatsApp updates.",
        "big_ticket_category": "Home Renovation",
        "big_ticket_merchant": "Livspace Interiors",
        "big_ticket_amount": 285000.0,
    },
    {
        "customer_id": "CUST-1002",
        "full_name": "Rahul Verma",
        "phone_masked": "+91-98XXX-XX719",
        "age": 43,
        "city": "Bengaluru",
        "occupation": "Principal Enterprise Architect",
        "employer_tier": "Tier-1 Global IT",
        "monthly_income": 395000.0,
        "avg_monthly_balance": 1180000.0,
        "aum": 4800000.0,
        "credit_score": 792,
        "relationship_tenure_months": 84,
        "existing_products": ["Salary Account", "Home Loan", "Wealth Demat"],
        "existing_emi_monthly": 68000.0,
        "credit_card_utilization_pct": 31.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 12,
        "archetype": "pl_high_propensity",
        "life_event": "Child Overseas Education",
        "note_summary": "Discussed upcoming university tuition and housing deposit for daughter's Masters program; interested in zero-processing-fee flexible term options.",
        "big_ticket_category": "Education",
        "big_ticket_merchant": "Flywire Overseas Tuition",
        "big_ticket_amount": 310000.0,
    },
    {
        "customer_id": "CUST-1003",
        "full_name": "Ananya Iyer",
        "phone_masked": "+91-99XXX-XX108",
        "age": 39,
        "city": "Chennai",
        "occupation": "Senior Consultant Surgeon",
        "employer_tier": "Leading Hospital Group",
        "monthly_income": 420000.0,
        "avg_monthly_balance": 1620000.0,
        "aum": 6100000.0,
        "credit_score": 815,
        "relationship_tenure_months": 92,
        "existing_products": ["Privilege Savings", "Credit Card", "Term Deposit"],
        "existing_emi_monthly": 45000.0,
        "credit_card_utilization_pct": 28.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 6,
        "archetype": "pl_high_propensity",
        "life_event": "Medical Practice Upgrade",
        "note_summary": "Upgrading diagnostic suite equipment this quarter; asked RM about 24-hour express disbursal options and preferential Platinum rate.",
        "big_ticket_category": "Medical",
        "big_ticket_merchant": "MedTech Diagnostics India",
        "big_ticket_amount": 340000.0,
    },
    {
        "customer_id": "CUST-1004",
        "full_name": "Vikram Mehta",
        "phone_masked": "+91-98XXX-XX883",
        "age": 46,
        "city": "Delhi",
        "occupation": "Managing Partner - Legal",
        "employer_tier": "Tier-1 Law Firm",
        "monthly_income": 480000.0,
        "avg_monthly_balance": 1950000.0,
        "aum": 7400000.0,
        "credit_score": 804,
        "relationship_tenure_months": 102,
        "existing_products": ["Imperia Savings", "Credit Card", "Overdraft"],
        "existing_emi_monthly": 52000.0,
        "credit_card_utilization_pct": 22.0,
        "whatsapp_opt_in": False,
        "dnd_registered": True,
        "preferred_language": "English",
        "preferred_channel": "In-Branch",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 14,
        "archetype": "pl_high_propensity",
        "life_event": "Home Renovation",
        "note_summary": "Enquired during branch visit about short-tenure liquidity for farmhouse remodeling. Strictly DND / no WhatsApp consent.",
        "big_ticket_category": "Home Renovation",
        "big_ticket_merchant": "Architectural Studio Delhi",
        "big_ticket_amount": 390000.0,
    },
    {
        "customer_id": "CUST-1005",
        "full_name": "Arjun Nair",
        "phone_masked": "+91-97XXX-XX230",
        "age": 44,
        "city": "Mumbai",
        "occupation": "Tech Founder & Angel Investor",
        "employer_tier": "Private Business",
        "monthly_income": 550000.0,
        "avg_monthly_balance": 4200000.0,
        "aum": 11800000.0,
        "credit_score": 828,
        "relationship_tenure_months": 110,
        "existing_products": ["Private Savings", "Fixed Deposit", "Demat"],
        "existing_emi_monthly": 0.0,
        "credit_card_utilization_pct": 9.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 11,
        "archetype": "wealth_idle_cash",
        "life_event": "FD Maturity & Surplus Liquidity",
        "note_summary": "INR 25L Fixed Deposit maturing next week; holding heavy idle cash in savings account with zero borrowing appetite. Looking for tax-efficient yield.",
        "big_ticket_category": "Investment/SIP",
        "big_ticket_merchant": "Bluechip Mutual Fund AMC",
        "big_ticket_amount": 250000.0,
    },
    {
        "customer_id": "CUST-1006",
        "full_name": "Meera Krishnan",
        "phone_masked": "+91-98XXX-XX564",
        "age": 37,
        "city": "Hyderabad",
        "occupation": "Director of Engineering",
        "employer_tier": "Tier-1 Product MNC",
        "monthly_income": 360000.0,
        "avg_monthly_balance": 2650000.0,
        "aum": 6400000.0,
        "credit_score": 812,
        "relationship_tenure_months": 72,
        "existing_products": ["Privilege Savings", "Basic Credit Card", "Mutual Fund SIP"],
        "existing_emi_monthly": 22000.0,
        "credit_card_utilization_pct": 18.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 8,
        "archetype": "card_and_wealth",
        "life_event": "International Travel",
        "note_summary": "Planning 3-week Europe family vacation next month; mentioned high forex markup on her existing basic card and idle savings surplus.",
        "big_ticket_category": "Travel",
        "big_ticket_merchant": "Lufthansa & Marriott Europe",
        "big_ticket_amount": 420000.0,
    },
    {
        "customer_id": "CUST-1007",
        "full_name": "Rohan Kulkarni",
        "phone_masked": "+91-96XXX-XX945",
        "age": 35,
        "city": "Pune",
        "occupation": "Senior Engineering Manager",
        "employer_tier": "Tier-1 Tech MNC",
        "monthly_income": 215000.0,
        "avg_monthly_balance": 780000.0,
        "aum": 2450000.0,
        "credit_score": 778,
        "relationship_tenure_months": 58,
        "existing_products": ["Salary Account", "Personal Loan", "Credit Card"],
        "existing_emi_monthly": 36000.0,
        "credit_card_utilization_pct": 34.0,
        "whatsapp_opt_in": True,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "WhatsApp",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 15,
        "archetype": "topup_eligible",
        "life_event": "Family Wedding",
        "note_summary": "18 months of clean EMI track record on existing loan; sibling's wedding coming up next month, open to a consolidated top-up loan.",
        "big_ticket_category": "Travel",
        "big_ticket_merchant": "Taj Hotels Udaipur",
        "big_ticket_amount": 195000.0,
    },
    {
        "customer_id": "CUST-1008",
        "full_name": "Kavita Deshmukh",
        "phone_masked": "+91-98XXX-XX301",
        "age": 41,
        "city": "Ahmedabad",
        "occupation": "Director - Textile Exports",
        "employer_tier": "Mid-Market Enterprise",
        "monthly_income": 290000.0,
        "avg_monthly_balance": 1120000.0,
        "aum": 3900000.0,
        "credit_score": 785,
        "relationship_tenure_months": 66,
        "existing_products": ["Current Plus", "Savings Account", "Credit Card"],
        "existing_emi_monthly": 35000.0,
        "credit_card_utilization_pct": 29.0,
        "whatsapp_opt_in": False,
        "dnd_registered": False,
        "preferred_language": "English",
        "preferred_channel": "Phone Call",
        "rm_assigned": "Aarav Kapoor",
        "last_contact_days_ago": 10,
        "archetype": "pl_high_propensity",
        "life_event": "Working Capital Bridge",
        "note_summary": "Needs seasonal bridge liquidity for showroom expansion; has NOT opted into WhatsApp marketing yet—prefers direct RM phone call.",
        "big_ticket_category": "Business Expense",
        "big_ticket_merchant": "Gujarat Commercial Interiors",
        "big_ticket_amount": 240000.0,
    },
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
OCCUPATIONS_BY_ARCHETYPE = {
    "pl_high_propensity": [
        ("Senior Product Manager", "Tier-1 Tech MNC"),
        ("Associate Director - Finance", "Global Consulting"),
        ("Principal Cloud Engineer", "Tier-1 Product MNC"),
        ("Orthopedic Specialist", "Private Healthcare"),
    ],
    "wealth_idle_cash": [
        ("Managing Director", "Private Enterprise"),
        ("Senior Partner", "Advisory Firm"),
        ("Chief Revenue Officer", "Enterprise SaaS"),
        ("Independent Investor", "Family Office"),
    ],
    "card_and_wealth": [
        ("VP Strategy", "Fortune 500 MNC"),
        ("Head of Design", "Global Tech"),
        ("Aviation Consultant", "Private Aviation"),
    ],
    "topup_eligible": [
        ("Lead Systems Architect", "Tier-1 IT Services"),
        ("Regional Sales Head", "FMCG MNC"),
        ("Chartered Accountant", "Independent Practice"),
    ],
    "silver_or_ineligible": [
        ("Operations Executive", "Mid-Market Firm"),
        ("Retail Store Manager", "Retail Chain"),
        ("Junior Analyst", "IT Services"),
        ("Freelance Designer", "Self-Employed"),
    ],
}

LIFE_EVENT_NOTES = {
    "Home Renovation": (
        "Home Renovation",
        "Shared plans for apartment remodeling over the next 60 days; prefers flexible EMI tenure without liquidating investments.",
        "Home Renovation",
        "Livspace / HomeLane",
    ),
    "Child Overseas Education": (
        "Child Overseas Education",
        "Enquired about upcoming semester fee & living expenses remittance; comparing personal loan vs education bridge options.",
        "Education",
        "University Fee Portal",
    ),
    "Medical": (
        "Planned Medical Procedure",
        "Asked about quick liquidity options to cover upcoming family surgical expenses above insurance cap.",
        "Medical",
        "Apollo Specialty Hospital",
    ),
    "Family Wedding": (
        "Family Wedding",
        "Mentioned family wedding preparations next month; exploring short-term personal credit facility.",
        "Travel",
        "Royal Heritage Venues",
    ),
    "FD Maturity & Surplus Liquidity": (
        "FD Maturity & Surplus Liquidity",
        "Large Fixed Deposit maturing soon; holding high idle savings balance and looking for higher post-tax yield.",
        "Investment/SIP",
        "HDFC / ICICI AMC",
    ),
    "International Travel": (
        "International Travel",
        "Frequent international flyers; discussed airport lounge benefits and zero forex markup credit card upgrades.",
        "Travel",
        "Emirates & Hilton",
    ),
}


def _generate_synthetic_customers(rng: random.Random) -> list[dict]:
    profiles = list(ANCHOR_PROFILES)
    used_names = {p["full_name"] for p in profiles}

    archetype_plan = (
        ["pl_high_propensity"] * 17
        + ["wealth_idle_cash"] * 11
        + ["card_and_wealth"] * 6
        + ["topup_eligible"] * 10
        + ["silver_or_ineligible"] * 23
    )
    rng.shuffle(archetype_plan)

    for idx, archetype in enumerate(archetype_plan, start=9):
        while True:
            fn = rng.choice(FIRST_NAMES).capitalize()
            ln = rng.choice(LAST_NAMES)
            full_name = f"{fn} {ln}"
            if full_name not in used_names:
                used_names.add(full_name)
                break

        city = rng.choice(CITIES)
        occupation, employer_tier = rng.choice(OCCUPATIONS_BY_ARCHETYPE[archetype])
        phone_masked = f"+91-9{rng.randint(6,9)}XXX-XX{rng.randint(100,999)}"
        age = rng.randint(27, 56)

        if archetype == "pl_high_propensity":
            income = round(rng.uniform(165000, 410000), -3)
            balance = round(rng.uniform(650000, 1850000), -4)
            aum = round(rng.uniform(2200000, 6800000), -4)
            credit_score = rng.randint(748, 825)
            tenure = rng.randint(36, 108)
            existing_emi = round(income * rng.uniform(0.08, 0.22), -3)
            cc_util = round(rng.uniform(18.0, 38.0), 1)
            products = rng.sample(
                ["Salary Account", "Privilege Savings", "Credit Card", "Mutual Fund SIP", "Demat"],
                k=3,
            )
            opt_in = idx not in (14, 29)
            dnd = idx == 21
            last_contact = rng.randint(4, 22)
            event_key = rng.choice(["Home Renovation", "Child Overseas Education", "Medical", "Family Wedding"])
            life_event, note_summary, big_cat, big_merch = LIFE_EVENT_NOTES[event_key]
            big_amt = round(rng.uniform(160000, 360000), -3)

        elif archetype == "wealth_idle_cash":
            income = round(rng.uniform(260000, 580000), -3)
            balance = round(rng.uniform(1900000, 5200000), -4)
            aum = round(rng.uniform(4800000, 14500000), -4)
            credit_score = rng.randint(770, 845)
            tenure = rng.randint(48, 132)
            existing_emi = round(income * rng.uniform(0.0, 0.08), -3)
            cc_util = round(rng.uniform(5.0, 18.0), 1)
            products = ["Private Savings", "Fixed Deposit", "Demat", "Mutual Fund SIP"]
            opt_in = True
            dnd = False
            last_contact = rng.randint(7, 25)
            life_event, note_summary, big_cat, big_merch = LIFE_EVENT_NOTES["FD Maturity & Surplus Liquidity"]
            big_amt = round(rng.uniform(200000, 450000), -3)

        elif archetype == "card_and_wealth":
            income = round(rng.uniform(210000, 450000), -3)
            balance = round(rng.uniform(1500000, 3100000), -4)
            aum = round(rng.uniform(3800000, 8500000), -4)
            credit_score = rng.randint(765, 835)
            tenure = rng.randint(42, 96)
            existing_emi = round(income * rng.uniform(0.05, 0.16), -3)
            cc_util = round(rng.uniform(12.0, 29.0), 1)
            products = ["Privilege Savings", "Basic Credit Card", "Mutual Fund SIP"]
            opt_in = True
            dnd = False
            last_contact = rng.randint(6, 20)
            life_event, note_summary, big_cat, big_merch = LIFE_EVENT_NOTES["International Travel"]
            big_amt = round(rng.uniform(220000, 420000), -3)

        elif archetype == "topup_eligible":
            income = round(rng.uniform(140000, 280000), -3)
            balance = round(rng.uniform(520000, 1300000), -4)
            aum = round(rng.uniform(1800000, 4200000), -4)
            credit_score = rng.randint(735, 805)
            tenure = rng.randint(30, 84)
            existing_emi = round(income * rng.uniform(0.15, 0.28), -3)
            cc_util = round(rng.uniform(20.0, 42.0), 1)
            products = ["Salary Account", "Personal Loan", "Credit Card"]
            opt_in = idx != 42
            dnd = False
            last_contact = rng.randint(8, 28)
            event_key = rng.choice(["Home Renovation", "Family Wedding"])
            life_event, note_summary, big_cat, big_merch = LIFE_EVENT_NOTES[event_key]
            big_amt = round(rng.uniform(120000, 240000), -3)

        else:
            income = round(rng.uniform(42000, 115000), -3)
            balance = round(rng.uniform(55000, 320000), -3)
            aum = round(rng.uniform(150000, 950000), -3)
            credit_score = rng.randint(625, 735)
            tenure = rng.randint(6, 42)
            existing_emi = round(income * rng.uniform(0.32, 0.58), -3)
            cc_util = round(rng.uniform(45.0, 88.0), 1)
            products = rng.sample(["Savings Account", "Debit Card", "Credit Card"], k=2)
            opt_in = rng.random() > 0.25
            dnd = rng.random() < 0.2
            last_contact = rng.randint(25, 95)
            life_event = "None"
            note_summary = "Routine quarterly account check-in; high existing EMI commitments and moderate liquidity."
            big_cat = "Dining"
            big_merch = "City Dining & Retail"
            big_amt = round(rng.uniform(12000, 35000), -3)

        profiles.append(
            {
                "customer_id": f"CUST-{1000 + idx}",
                "full_name": full_name,
                "phone_masked": phone_masked,
                "age": age,
                "city": city,
                "occupation": occupation,
                "employer_tier": employer_tier,
                "monthly_income": income,
                "avg_monthly_balance": balance,
                "aum": aum,
                "credit_score": credit_score,
                "relationship_tenure_months": tenure,
                "existing_products": products,
                "existing_emi_monthly": existing_emi,
                "credit_card_utilization_pct": cc_util,
                "whatsapp_opt_in": opt_in,
                "dnd_registered": dnd,
                "preferred_language": "English",
                "preferred_channel": "WhatsApp" if (opt_in and not dnd) else "Phone Call",
                "rm_assigned": "Aarav Kapoor",
                "last_contact_days_ago": last_contact,
                "archetype": archetype,
                "life_event": life_event,
                "note_summary": note_summary,
                "big_ticket_category": big_cat,
                "big_ticket_merchant": big_merch,
                "big_ticket_amount": big_amt,
            }
        )

    return profiles


def _generate_transactions_for_customer(
    profile: dict, today: date, rng: random.Random, tx_counter_start: int
) -> tuple[list[Transaction], int]:
    txs: list[Transaction] = []
    cid = profile["customer_id"]
    income = profile["monthly_income"]
    emi = profile["existing_emi_monthly"]
    archetype = profile["archetype"]
    counter = tx_counter_start

    for m in range(6):
        salary_date = today - timedelta(days=m * 30 + rng.randint(1, 4))
        counter += 1
        txs.append(
            Transaction(
                tx_id=f"TX-{counter:06d}",
                customer_id=cid,
                tx_date=salary_date,
                amount=round(income * rng.uniform(0.98, 1.03), 2),
                tx_type="CREDIT",
                category="Salary",
                merchant=profile["employer_tier"],
                description=f"Monthly income credit - {profile['occupation']}",
            )
        )

        if emi > 0:
            emi_date = today - timedelta(days=m * 30 + rng.randint(5, 9))
            counter += 1
            txs.append(
                Transaction(
                    tx_id=f"TX-{counter:06d}",
                    customer_id=cid,
                    tx_date=emi_date,
                    amount=emi,
                    tx_type="DEBIT",
                    category="EMI",
                    merchant="Bank Loan Auto-Debit",
                    description="Scheduled monthly EMI debit",
                )
            )

        routine_date = today - timedelta(days=m * 30 + rng.randint(10, 22))
        counter += 1
        routine_cat = rng.choice(["Dining", "Credit Card Payment", "Electronics", "Rent"])
        routine_amt = round(income * rng.uniform(0.08, 0.18), 2)
        txs.append(
            Transaction(
                tx_id=f"TX-{counter:06d}",
                customer_id=cid,
                tx_date=routine_date,
                amount=routine_amt,
                tx_type="DEBIT",
                category=routine_cat,
                merchant=f"{profile['city']} Merchant Hub",
                description=f"Monthly {routine_cat.lower()} spend",
            )
        )

        if archetype in ("wealth_idle_cash", "card_and_wealth") and m in (1, 2):
            counter += 1
            txs.append(
                Transaction(
                    tx_id=f"TX-{counter:06d}",
                    customer_id=cid,
                    tx_date=today - timedelta(days=m * 28 + 3),
                    amount=round(income * rng.uniform(0.6, 1.1), 2),
                    tx_type="CREDIT",
                    category="Investment/SIP",
                    merchant="Treasury / Bonus Payout",
                    description="Surplus liquidity inflow / dividend credit",
                )
            )

    big_amt = profile["big_ticket_amount"]
    if archetype in ("pl_high_propensity", "topup_eligible", "card_and_wealth"):
        for split_idx, frac in enumerate((0.62, 0.38)):
            counter += 1
            txs.append(
                Transaction(
                    tx_id=f"TX-{counter:06d}",
                    customer_id=cid,
                    tx_date=today - timedelta(days=rng.randint(5, 58) + split_idx * 12),
                    amount=round(big_amt * frac, 2),
                    tx_type="DEBIT",
                    category=profile["big_ticket_category"],
                    merchant=profile["big_ticket_merchant"],
                    description=f"High-value {profile['big_ticket_category']} transaction",
                )
            )
    elif archetype == "wealth_idle_cash":
        counter += 1
        txs.append(
            Transaction(
                tx_id=f"TX-{counter:06d}",
                customer_id=cid,
                tx_date=today - timedelta(days=rng.randint(7, 35)),
                amount=round(big_amt, 2),
                tx_type="CREDIT",
                category="Investment/SIP",
                merchant="Maturing Term Deposit Credit",
                description="Term deposit maturity credit to savings",
            )
        )

    return txs, counter


def _generate_historical_outcomes(rng: random.Random, count: int = 300) -> list[HistoricalCampaignOutcome]:
    rows: list[HistoricalCampaignOutcome] = []
    for i in range(1, count + 1):
        monthly_income = round(rng.uniform(45000, 480000), -3)
        avg_balance = round(monthly_income * rng.uniform(1.2, 6.5), -3)
        aum = round(avg_balance * rng.uniform(1.5, 4.5), -3)
        credit_score = rng.randint(610, 845)
        tenure = rng.randint(6, 120)
        dti_ratio = round(rng.uniform(0.04, 0.62), 3)
        cc_util = round(rng.uniform(5.0, 85.0), 1)
        big_ticket = round(rng.choice([0.0, rng.uniform(80000, 420000)]), -3)
        balance_trend = round(rng.uniform(-25.0, 28.0), 2)
        has_life_event = 1 if (big_ticket > 120000 and rng.random() > 0.2) or rng.random() > 0.65 else 0
        last_contact = rng.randint(2, 90)
        prod_count = rng.randint(1, 5)

        logit = (
            -1.45
            + 0.009 * (credit_score - 720)
            + 0.35 * (monthly_income / 100000.0)
            + 0.45 * (big_ticket / 100000.0)
            + 1.35 * has_life_event
            - 3.4 * max(0.0, dti_ratio - 0.25)
            - 0.015 * max(0, last_contact - 20)
            + 0.012 * (tenure / 12.0)
            - 0.008 * max(0.0, balance_trend - 10.0)
            + rng.gauss(0.0, 0.55)
        )
        prob = 0.04 if (credit_score < 680 or dti_ratio > 0.56) else 1.0 / (1.0 + math.exp(-logit))
        converted = 1 if rng.random() < prob else 0
        rows.append(
            HistoricalCampaignOutcome(
                record_id=f"HIST-{i:04d}",
                monthly_income=monthly_income,
                avg_monthly_balance=avg_balance,
                aum=aum,
                credit_score=credit_score,
                relationship_tenure_months=tenure,
                dti_ratio=dti_ratio,
                credit_card_utilization_pct=cc_util,
                big_ticket_spend_90d=big_ticket,
                balance_trend_pct=balance_trend,
                has_life_event_signal=has_life_event,
                last_contact_days_ago=last_contact,
                existing_product_count=prod_count,
                converted_personal_loan=converted,
            )
        )
    return rows


def seed_database_if_empty(database_url: str | None = None, force: bool = False) -> dict[str, int]:
    """Populate SQLite with deterministic banking CRM data if empty (or forced)."""
    counts = get_table_counts(database_url)
    if counts["customers"] > 0 and not force:
        return {
            "customers": counts["customers"],
            "transactions": counts["transactions"],
            "notes": counts["notes"],
            "historical_outcomes": counts["historical_outcomes"],
        }

    rng = random.Random(42)
    today = date.today()
    profiles = _generate_synthetic_customers(rng)

    tx_counter = 0
    note_counter = 0
    customer_rows = []
    all_txs: list[Transaction] = []
    all_notes: list[RMInteractionNote] = []

    for p in profiles:
        customer_rows.append(
            (
                p["customer_id"],
                p["full_name"],
                p["phone_masked"],
                p["age"],
                p["city"],
                p["occupation"],
                p["employer_tier"],
                p["monthly_income"],
                p["avg_monthly_balance"],
                p["aum"],
                p["credit_score"],
                p["relationship_tenure_months"],
                json.dumps(p["existing_products"]),
                p["existing_emi_monthly"],
                p["credit_card_utilization_pct"],
                1 if p["whatsapp_opt_in"] else 0,
                1 if p["dnd_registered"] else 0,
                p["preferred_language"],
                p["preferred_channel"],
                p["rm_assigned"],
                p["last_contact_days_ago"],
            )
        )

        txs, tx_counter = _generate_transactions_for_customer(p, today, rng, tx_counter)
        all_txs.extend(txs)

        note_counter += 1
        all_notes.append(
            RMInteractionNote(
                note_id=f"NOTE-{note_counter:05d}",
                customer_id=p["customer_id"],
                note_date=today - timedelta(days=p["last_contact_days_ago"]),
                channel=p["preferred_channel"],
                summary=p["note_summary"],
                life_event_tag=p["life_event"],
                sentiment="Positive" if p["archetype"] != "silver_or_ineligible" else "Neutral",
            )
        )
        if p["archetype"] in ("pl_high_propensity", "wealth_idle_cash", "card_and_wealth"):
            note_counter += 1
            all_notes.append(
                RMInteractionNote(
                    note_id=f"NOTE-{note_counter:05d}",
                    customer_id=p["customer_id"],
                    note_date=today - timedelta(days=p["last_contact_days_ago"] + 38),
                    channel="Phone Call",
                    summary="Quarterly portfolio review completed; customer satisfied with digital service responsiveness.",
                    life_event_tag="Portfolio Review",
                    sentiment="Positive",
                )
            )

    hist_rows = _generate_historical_outcomes(rng, count=300)

    with db_connection(database_url) as conn:
        if force:
            conn.execute("DELETE FROM transactions")
            conn.execute("DELETE FROM rm_interaction_notes")
            conn.execute("DELETE FROM customers")
            conn.execute("DELETE FROM historical_campaign_outcomes")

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
            customer_rows,
        )
        conn.executemany(
            """
            INSERT INTO transactions (
                tx_id, customer_id, tx_date, amount, tx_type, category, merchant, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (t.tx_id, t.customer_id, t.tx_date.isoformat(), t.amount, t.tx_type, t.category, t.merchant, t.description)
                for t in all_txs
            ],
        )
        conn.executemany(
            """
            INSERT INTO rm_interaction_notes (
                note_id, customer_id, note_date, channel, summary, life_event_tag, sentiment
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (n.note_id, n.customer_id, n.note_date.isoformat(), n.channel, n.summary, n.life_event_tag, n.sentiment)
                for n in all_notes
            ],
        )
        conn.executemany(
            """
            INSERT INTO historical_campaign_outcomes (
                record_id, monthly_income, avg_monthly_balance, aum, credit_score,
                relationship_tenure_months, dti_ratio, credit_card_utilization_pct,
                big_ticket_spend_90d, balance_trend_pct, has_life_event_signal,
                last_contact_days_ago, existing_product_count, converted_personal_loan
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    h.record_id,
                    h.monthly_income,
                    h.avg_monthly_balance,
                    h.aum,
                    h.credit_score,
                    h.relationship_tenure_months,
                    h.dti_ratio,
                    h.credit_card_utilization_pct,
                    h.big_ticket_spend_90d,
                    h.balance_trend_pct,
                    h.has_life_event_signal,
                    h.last_contact_days_ago,
                    h.existing_product_count,
                    h.converted_personal_loan,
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
