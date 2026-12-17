# FinSight — Conversation-Based Agentic AI for Banking CRM

An executive-grade, stateful **Agentic AI Relationship Manager (RM) Copilot** designed for retail and wealth banking CRM workflows. Given natural-language requests such as:

> *"Find high-value customers likely to convert for a personal loan this month and generate personalized WhatsApp messages."*

the system decomposes the goal, queries 6-month customer transaction histories, segments Platinum/Gold relationships, predicts conversion likelihood with an explainable **NumPy + SciPy** ML + heuristics engine, retrieves policy/promo knowledge via hybrid RAG, computes personalized product eligibility, and validates every outreach draft against deterministic banking compliance rules.

---

## 1. Architecture Diagram

```mermaid
flowchart TD
    RM["Relationship Manager (Web Dashboard UI)"] --> API["FastAPI Backend (/api/chat, /api/customers, /api/sessions)"]
    API --> LG["Stateful Agent Graph (SQLite Thread Checkpointer)"]

    subgraph Orchestration["Agentic Orchestration (src/agent/)"]
        LG --> P["Planner Node (Task Decomposition)"]
        P --> A["Agent Reasoning Loop (OpenAI Tool Calling)"]
        A --> T["Tool Executor Node"]
        T --> A
        A --> S["Synthesizer Node (Grounded Cards + Memory)"]
    end

    subgraph Tools["Typed Tool Layer (src/tools/crm_tools.py)"]
        T --> T1["query_customers_and_transactions"]
        T --> T2["identify_high_value_customers"]
        T --> T3["predict_conversion_likelihood"]
        T --> T4["get_customer_360_and_notes"]
        T --> T5["search_product_and_policy_kb"]
        T --> T6["recommend_suitable_products"]
        T --> T7["validate_whatsapp_outreach"]
        T --> T8["sync_crm_contacts_and_notes"]
        T --> T9["log_rm_action_to_crm"]
    end

    subgraph ExternalCRM["External CRM Integration (src/integrations/hubspot.py)"]
        T8 --> HS["HubSpot CRM v3 API (Contacts, Deals, Notes)"]
        T9 --> HS
    end

    subgraph Services["Deterministic Domain & ML Services (src/services/)"]
        T1 --> AN["Customer Analytics (6m Cashflow & DTI)"]
        T2 --> SEG["High-Value Segmentation (Platinum/Gold/Silver)"]
        T3 --> ML["NumPy + SciPy Logistic Regression + Heuristics"]
        T6 --> PROD["Product Eligibility & APR Pricing Engine"]
        T7 --> COMP["Compliance Guardrail (Opt-In/DND, PII, Fair Lending)"]
    end

    subgraph Persistence["Zero-Setup Local Persistence (./data/)"]
        AN --> SQL["SQLite CRM DB (75 Customers, 1600+ Txns, RM Notes)"]
        T5 --> VEC["SQLite Hybrid Vector Store (OpenAI / TF-IDF Fallback)"]
        LG --> CHK["SQLite Thread Checkpoint DB"]
        ML --> JOB["JSON Trained Propensity Artifact"]
    end

    LG -. "Tracing V2" .-> LS["LangSmith Observability (Project: ai-assignment)"]
```

---

## 2. Execution Flow (Multi-Turn Stateful Reasoning)

```mermaid
sequenceDiagram
    actor RM as Relationship Manager
    participant UI as CRM Web Dashboard
    participant Graph as Agent Graph
    participant Tools as CRM / ML / RAG Tools
    participant Guard as Compliance Validator

    RM->>UI: "Find high-value customers likely to convert for a personal loan..."
    UI->>Graph: POST /api/chat (session_id, message)
    Graph->>Graph: Planner Node decomposes intent, product, filters, tone
    Graph->>Tools: query_customers_and_transactions()
    Tools-->>Graph: Matching profiles + 6m spend & DTI
    Graph->>Tools: identify_high_value_customers(min_tier="Gold")
    Tools-->>Graph: Platinum & Gold value scores
    Graph->>Tools: predict_conversion_likelihood(target_product="personal_loan")
    Tools-->>Graph: Calibrated probabilities + top feature drivers
    Graph->>Tools: search_product_and_policy_kb() + recommend_suitable_products()
    Tools-->>Graph: Eligible limits, APR slabs, Zero Processing Fee promo
    Graph->>Tools: get_customer_360_and_notes()
    Tools-->>Graph: Life events (Home Renovation, Tuition, Clinic Upgrade) + Consent flags
    Graph->>Guard: validate_whatsapp_outreach(drafts)
    Guard-->>Graph: PASS for opted-in leads; BLOCKED for DND / non-opt-in
    Graph->>Graph: Synthesizer Node updates working_context & builds Lead/Outreach cards
    Graph-->>UI: Structured reply + Lead Scorecards + WhatsApp Cards + Full Trace
    RM->>UI: Follow-up: "Exclude DND, keep >70%, make tone formal"
    UI->>Graph: Resumes same thread_id from SQLite checkpointer
```

---

## 3. Tool Design & Usage

All domain logic is decoupled from the LLM inside `src/services/` and exposed via 9 strictly typed `@tool` definitions in `src/tools/crm_tools.py`:

| Tool Name | Purpose | Underlying Engine / Store | Key Outputs |
| :--- | :--- | :--- | :--- |
| `query_customers_and_transactions` | Filter customers and aggregate 6-month cashflows | SQLite (`customers`, `transactions`) + `customer_analytics.py` | Income, balance, AUM, DTI, 90d big-ticket spend, consent flags |
| `identify_high_value_customers` | Compute weighted 0–100 Customer Value Score | `segmentation.py` (AUM 35%, Bal 25%, Income 20%, Tenure 10%, Depth 10%) | Tier (`Platinum`, `Gold`, `Silver`) & breakdown |
| `predict_conversion_likelihood` | Estimate conversion probability with explainability | `conversion_model.py` (NumPy + SciPy L2 Logistic Regression + heuristics) | Probability (0–100%), Band (`High/Med/Low`), Top Drivers |
| `get_customer_360_and_notes` | Retrieve RM interaction history, life events & preferences | SQLite (`rm_interaction_notes`) + `customer_analytics.py` | Notable transactions, life-event tags, preferred channel |
| `search_product_and_policy_kb` | Retrieve product rules, monthly offers & outreach policies | `SQLiteHybridVectorStore` (OpenAI embeddings or TF-IDF fallback) | Ranked policy/offer chunks + relevance scores |
| `recommend_suitable_products` | Deterministic product eligibility & offer pricing | `product_engine.py` | Eligible products, max loan limit, indicative APR, monthly promo |
| `validate_whatsapp_outreach` | Mandatory pre-send compliance verification | `compliance.py` | `PASS` / `WARNING` / `BLOCKED`, violations, fallback action |
| `sync_crm_contacts_and_notes` | Inbound sync of live Contacts & Notes from external CRM | `integrations/hubspot.py` (HubSpot CRM v3) -> SQLite | Synced customer IDs, imported/updated counts, audit ID |
| `log_rm_action_to_crm` | Outbound write-back of Deal + compliance-checked Note | `integrations/hubspot.py` (HubSpot CRM v3) + `crm_sync_audit` | HubSpot Contact ID, Deal ID, Note ID, audit trail |

---

## 4. Key Design Decisions

1. **Hybrid LLM + Deterministic Banking Architecture**: LLMs excel at task planning, multi-turn disambiguation, and personalized copywriting—not arithmetic or policy enforcement. All SQL filtering, tiering, ML propensity scoring, APR calculation, and compliance blocking run deterministically in Python.
2. **Stateful Multi-Turn Memory (`SQLiteThreadCheckpointer`)**: Every conversation persists both message history and structured `working_context` (`shortlisted_customer_ids`, `active_product`, `last_tone`) in SQLite, enabling seamless follow-up refinements (*"exclude DND"*, *"make Priya's tone formal"*).
3. **Explainable Hybrid Propensity Scoring**: A **NumPy + SciPy** L2-regularized Logistic Regression pipeline (optimized with L-BFGS-B on standardized features) is trained on 300 historical campaign records and blended (70/30) with banking domain heuristics. Standardized feature contributions (`z * weights`) surface transparent driver reasons per customer.
4. **Zero-Setup Local Persistence**: SQLite hosts the CRM database, agent thread checkpoints, and hybrid vector chunks under `./data/`, requiring zero external database servers while remaining container-ready.
5. **Compliance-by-Design Guardrails**: Even if the LLM attempts to draft a WhatsApp message for a DND or non-opt-in customer (such as `Vikram Mehta` or `Kavita Deshmukh` in the seed dataset), `validate_whatsapp_outreach` deterministically blocks it and recommends an approved fallback channel.
6. **Built-In Traceability**: Every turn records Planner, Agent, Tool, and Synthesizer latencies and payloads into the UI **Reasoning & Tool Trace** panel, alongside optional **LangSmith** tracing (`ai-assignment`).

---

## 5. Trade-offs & Limitations

- **SQLite vs. Production Core Banking**: SQLite (`sqlite3`) provides instant local/container portability without external infrastructure, but concurrent multi-RM enterprise writes and billion-row analytics would require migrating the repository layer to PostgreSQL + `pgvector`.
- **Synthetic CRM & Historical Data**: The 75 customer profiles, ~1,600+ transactions, and 300 historical campaign outcomes are deterministically seeded for reproducible evaluation rather than live core-banking feeds.
- **Embedding Fallback**: When `OPENAI_API_KEY` is not yet configured or offline tests run, `SQLiteHybridVectorStore` falls back to pure-Python/NumPy TF-IDF cosine + lexical overlap scoring; once a valid OpenAI key is present, it automatically indexes dense `text-embedding-3-small` vectors.
- **Human-in-the-Loop Outreach**: WhatsApp messages are rendered as preview cards with copy/compliance badges rather than dispatched via a live Twilio/WhatsApp Business webhook, preventing accidental messaging in regulated banking demos.
- **Iterative Tool Latency**: Multi-step agent reasoning executes sequential LLM + tool round-trips (typically 4–8 seconds per turn depending on OpenAI API latency).

---

## 6. Setup & Run Instructions

### Prerequisites
- Python **3.12+** (or Docker / Docker Compose)
- An **OpenAI API Key** (for live agent reasoning & personalized drafting)

### Option A: Local Python Setup (Zero External DB Required)

1. **Clone the repository**
   ```bash
   git clone https://github.com/varunchach/Agentic-AI-for-Banking-CRM.git
   cd Agentic-AI-for-Banking-CRM
   ```

2. **Create environment & install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   # macOS / Linux:
   # source .venv/bin/activate && pip install -r requirements.txt
   ```

3. **Configure `.env`**
   Copy `.env.example` to `.env` and enter your OpenAI API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   OPENAI_API_KEY=sk-your-actual-openai-key
   OPENAI_MODEL=gpt-4o-mini
   # Optional: HubSpot Free Private App Token for bi-directional CRM sync
   HUBSPOT_ACCESS_TOKEN=pat-na1-your-hubspot-token
   ```
   *(Optional: add `LANGCHAIN_API_KEY` for LangSmith tracing under project `ai-assignment`.)*

   **HubSpot Free CRM Setup (Optional):**
   1. Create a free HubSpot developer/CRM account and go to **Settings → Integrations → Private Apps → Create a private app**.
   2. Enable scopes: `crm.objects.contacts.read`, `crm.objects.contacts.write`, `crm.objects.deals.read`, `crm.objects.deals.write`, plus Sales/Notes engagement scopes (`crm.objects.notes.read` / `crm.objects.notes.write` or `sales-email-read`).
   3. Copy the Private App token (`pat-...`) into `HUBSPOT_ACCESS_TOKEN` in `.env`, then use **Seed 8 Personas to HubSpot**, **Sync Contacts & Notes**, or **Push Deal & Note to HubSpot** directly from the UI.

4. **Start the application**
   ```bash
   # Windows:
   .\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
   # macOS / Linux:
   # uvicorn src.api.main:app --host 127.0.0.1 --port 8000
   ```
   On first startup, the app automatically initializes `./data/banking_crm.db`, seeds 75 customers + 6-month transactions + RM notes, builds the hybrid vector KB, and trains the NumPy/SciPy conversion model.

5. **Open the Dashboard**
   Visit **http://127.0.0.1:8000** in your browser.

---

### Option B: Run as a Container (Docker Compose)

1. Ensure `.env` exists with your `OPENAI_API_KEY`.
2. Build and launch:
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:8000**. Persistent SQLite data and model artifacts are stored in `./data/`.

---

### Running Automated Tests

```bash
.\.venv\Scripts\python.exe -m pytest -v
```
Tests run 100% offline using isolated temporary SQLite databases and a deterministic mock chat model—no OpenAI credits consumed.

---

## 7. Repository Structure

```text
├── src/
│   ├── agent/            # Stateful Planner -> Agent <-> Tools -> Synthesizer graph & SQLite checkpointer
│   ├── api/              # FastAPI app factory (main.py) & modular REST routes (routes.py)
│   ├── data/             # SQLite repository, deterministic 75-customer seeder, hybrid vector KB & docs
│   ├── integrations/     # Pluggable CRMConnector & HubSpot CRM v3 bi-directional adapter
│   ├── services/         # Pure domain logic: analytics, segmentation, ML propensity, products, compliance
│   ├── tools/            # 9 typed LangChain tools bridging the agent and services/CRM
│   └── ui/               # Zero-build Web Dashboard (HTML/CSS/JS) with Trace Inspector & CRM Explorer
├── docs/DEMO_SCRIPT.md   # Timed 7–8 min video walkthrough guide
├── tests/                # Offline pytest suite (services, tools, multi-turn graph, API, HubSpot mock)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## 8. Demo Scenarios (For 5–10 Min Walkthrough)

The UI includes one-click demo buttons and a timed walkthrough guide in [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) covering:
1. **Use Case 1 (Core Prompt)**: Identifying high-value Personal Loan prospects for this month + compliant personalized WhatsApp messages.
2. **Use Case 2 (Multi-Turn Refinement & Compliance)**: Filtering out DND / non-opt-in customers, tightening to `>70%` conversion likelihood, and adjusting tone to formal while highlighting the zero-processing-fee promo.
3. **Use Case 3 (Cross-Sell & Extensibility)**: Discovering Platinum customers with idle liquidity / maturing FDs better suited for **Private Wealth Advisory** or **Signature Travel Credit Card Upgrade** instead of a loan.
4. **Use Case 4 (Single-Customer Deep Dive)**: Pre-call RM 360 brief for **Priya Sharma (`CUST-1001`)**.
