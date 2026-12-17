# Demo Video Walkthrough Script (7–8 Minutes)

Use this timed guide when recording the 5–10 minute assignment demo video.

---

## 0:00 – 1:00 | Introduction & Architecture Overview
- Show the **FinSight RM Copilot** UI at `http://127.0.0.1:8000`.
- Point out the top status pills: **75 seeded customers & 1,600+ transactions** in SQLite, **NumPy/SciPy ML Propensity ROC-AUC**, **OpenAI GPT-4o-mini**, and **LangSmith (`ai-assignment`)**.
- Click **Explore CRM Database (75)** briefly to show real synthetic profiles, 6-month transactions, RM notes, and DND/opt-in consent flags (e.g., `Vikram Mehta` marked DND, `Priya Sharma` opted in).
- Explain the core architectural principle: **LLMs handle decomposition, reasoning, and personalization; deterministic Python + ML services handle SQL filtering, tiering, propensity math, APR pricing, and compliance checks.**

---

## 1:00 – 3:00 | Use Case 1: Core Personal Loan Discovery & WhatsApp Outreach
- Click **UC1: Personal Loan Leads (Core Prompt)** in the left sidebar and click **Run Agent**.
- Wait for the response and walk through:
  1. **Task Plan**: Expandable Planner decomposition steps.
  2. **Right-hand Reasoning & Tool Trace**: Show `query_customers_and_transactions` -> `identify_high_value_customers` -> `predict_conversion_likelihood` -> `search_product_and_policy_kb` -> `recommend_suitable_products` -> `get_customer_360_and_notes` -> `validate_whatsapp_outreach` with exact latencies.
  3. **Lead Scorecards**: Highlight `Priya Sharma` (Home Renovation), `Rahul Verma` (Child Overseas Education), `Ananya Iyer` (Medical Practice Upgrade) with Platinum tier badges, ML drivers, and personalized max limits/APRs.
  4. **WhatsApp Outreach & Compliance Badges**: Show `PASS` badges on opted-in customers vs. `BLOCKED` suppression if any DND/non-opt-in lead was evaluated.

---

## 3:00 – 4:30 | Use Case 2: Multi-Turn Context & Compliance Refinement
- **In the same conversation** (demonstrating `SQLiteThreadCheckpointer` state persistence), click **UC2: Refine >70% & Exclude DND (Follow-up)** and send.
- Point out in the **Task Plan** that `Followup=True` and the agent narrows down from the prior `working_context.shortlisted_customer_ids` without losing context.
- Show how DND / non-opt-in customers are excluded, threshold rises to >70%, and the WhatsApp copy shifts to a **formal executive tone** highlighting this month's **Zero Processing Fee** offer.

---

## 4:30 – 6:00 | Use Case 3: Cross-Sell & Extensibility (Wealth & Travel Card)
- Click **+ New RM Conversation**, then select **UC3: Platinum Idle-Cash Cross-Sell** and run.
- Highlight how the same modular tools pivot seamlessly from Personal Loans to **Private Wealth Advisory / Structured FD Plus** (`Arjun Nair` with maturing ₹25L FD & idle cash) and **Signature Travel Credit Card Upgrade** (`Meera Krishnan` with Europe travel & forex spend).

---

## 6:00 – 7:00 | Bi-Directional HubSpot CRM Integration (Optional Live Demo)
- If `HUBSPOT_ACCESS_TOKEN` is configured, click **Sync Contacts & Notes** in the left sidebar to pull live HubSpot contacts/notes into SQLite, then click **Push Deal & Note to HubSpot** on a qualified lead card to create an associated **HubSpot Deal** and **RM Note** in real time.

---

## 7:00 – 8:00 | Architecture Trade-offs, LangSmith & Wrap-Up
- Open your **LangSmith (`ai-assignment`)** dashboard in another tab (optional) to show live end-to-end trace spans.
- Summarize key trade-offs from `README.md`:
  - SQLite zero-setup portability vs. Postgres + `pgvector` for multi-RM enterprise scale.
  - Deterministic compliance & ML scoring outside the LLM to eliminate hallucinated rates or DND violations.
  - Simulated WhatsApp preview with human-in-the-loop RM approval before sending.
