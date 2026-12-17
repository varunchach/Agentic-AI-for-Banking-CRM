"""Isolated SQLite DB, ML artifact, and tool singleton fixtures for tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.api.main import bootstrap_application, set_agent
from src.config import get_settings
from src.data.database import reset_engine_cache
from src.tools.crm_tools import reset_tool_singletons


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch):
    """Point every test to fresh temporary SQLite databases and disable remote LangSmith."""
    db_path = tmp_path / "test_crm.db"
    ckpt_path = tmp_path / "test_ckpt.db"
    model_path = tmp_path / "test_model.joblib"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(ckpt_path))
    monkeypatch.setenv("MODEL_ARTIFACT_PATH", str(model_path))
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "your_langsmith_api_key_here")
    monkeypatch.setenv("HUBSPOT_ACCESS_TOKEN", "your_hubspot_access_token_here")

    get_settings.cache_clear()
    reset_engine_cache()
    reset_tool_singletons()
    set_agent(None)

    yield {
        "db_path": db_path,
        "ckpt_path": ckpt_path,
        "model_path": model_path,
    }

    set_agent(None)
    reset_tool_singletons()
    reset_engine_cache()
    get_settings.cache_clear()
    os.environ["LANGCHAIN_TRACING_V2"] = "false"


@pytest.fixture
def seeded_app(isolated_env):
    """Bootstrap SQLite schema, 75 seeded customers, vector KB, and trained ML model."""
    return bootstrap_application()
