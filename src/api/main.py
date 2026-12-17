"""FastAPI entrypoint, lifespan bootstrap, health check, and UI static serving."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.agent.graph import BankingCRMAgent
from src.api.routes import router as api_router
from src.config import configure_langsmith_env, get_settings
from src.data.database import get_table_counts, init_db
from src.data.seed import seed_database_if_empty
from src.tools.crm_tools import get_conversion_service, get_vector_store

UI_DIR = Path(__file__).resolve().parent.parent / "ui"
_agent_instance: BankingCRMAgent | None = None


def get_agent() -> BankingCRMAgent:
    """Return the singleton stateful agent instance."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = BankingCRMAgent()
    return _agent_instance


def set_agent(agent: BankingCRMAgent | None) -> None:
    """Inject or reset the agent singleton (used by isolated test suites)."""
    global _agent_instance
    _agent_instance = agent


def bootstrap_application() -> dict[str, Any]:
    """Initialize SQLite schema, deterministic seed data, hybrid vector KB, and ML model."""
    settings = get_settings()
    langsmith_active = configure_langsmith_env(settings)
    init_db()
    seed_stats = seed_database_if_empty()
    kb_chunks = get_vector_store().index_documents()
    ml_metrics = get_conversion_service().ensure_trained()
    return {
        "seed_stats": seed_stats,
        "kb_chunks": kb_chunks,
        "ml_metrics": ml_metrics,
        "langsmith_active": langsmith_active,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    bootstrap_application()
    get_agent()
    yield
    if _agent_instance is not None:
        _agent_instance.close()


app = FastAPI(
    title="FinSight — Agentic AI Banking CRM Copilot",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

app.include_router(api_router)


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    """Return database counts, ML metrics, and OpenAI / LangSmith / HubSpot status."""
    settings = get_settings()
    conv_service = get_conversion_service()
    if not conv_service.metrics:
        try:
            conv_service.ensure_trained()
        except Exception:
            pass

    counts = get_table_counts()
    return {
        "status": "ok",
        "customers_count": counts["customers"],
        "transactions_count": counts["transactions"],
        "notes_count": counts["notes"],
        "kb_chunks_count": counts["kb_chunks"],
        "ml_model_metrics": conv_service.metrics,
        "openai_configured": settings.has_valid_openai_key,
        "openai_model": settings.openai_model,
        "langsmith_enabled": settings.langsmith_enabled,
        "langsmith_project": settings.langchain_project,
        "hubspot_configured": settings.has_valid_hubspot_key,
    }
