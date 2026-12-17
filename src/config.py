"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    cleaned = value.strip().lower()
    if not cleaned:
        return True
    placeholder_markers = (
        "your_",
        "placeholder",
        "changeme",
        "sk-xxxx",
        "insert_",
        "<your",
    )
    return any(cleaned.startswith(marker) or marker in cleaned for marker in placeholder_markers)


class Settings(BaseSettings):
    """Central settings for CRM DB, ML artifacts, OpenAI LLM, and LangSmith."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = "your_openai_api_key_here"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'banking_crm.db').as_posix()}"
    checkpoint_db_path: str = str(PROJECT_ROOT / "data" / "agent_checkpoints.db")
    model_artifact_path: str = str(PROJECT_ROOT / "data" / "conversion_model.json")

    langchain_tracing_v2: str = "true"
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langchain_api_key: str = "your_langsmith_api_key_here"
    langchain_project: str = "ai-assignment"

    hubspot_access_token: str = "your_hubspot_access_token_here"
    hubspot_base_url: str = "https://api.hubapi.com"
    hubspot_deal_pipeline: str = "default"
    hubspot_deal_stage: str = "appointmentscheduled"

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def has_valid_openai_key(self) -> bool:
        return not _is_placeholder(self.openai_api_key)

    @property
    def has_valid_langsmith_key(self) -> bool:
        return not _is_placeholder(self.langchain_api_key)

    @property
    def langsmith_enabled(self) -> bool:
        return self.has_valid_langsmith_key and self.langchain_tracing_v2.lower() == "true"

    @property
    def has_valid_hubspot_key(self) -> bool:
        return not _is_placeholder(self.hubspot_access_token)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def configure_langsmith_env(settings: Settings | None = None) -> bool:
    """Export LangSmith environment variables when a valid key is configured."""
    cfg = settings or get_settings()
    if cfg.langsmith_enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = cfg.langchain_endpoint
        os.environ["LANGCHAIN_API_KEY"] = cfg.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = cfg.langchain_project
        return True

    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    return False
