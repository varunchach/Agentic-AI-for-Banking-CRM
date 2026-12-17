"""Abstract interface for bi-directional external CRM connectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CRMConnector(ABC):
    """Contract for syncing contacts/notes inbound and pushing leads/deals/notes outbound."""

    provider: str = "base"

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """True if valid external CRM credentials are configured."""

    @abstractmethod
    def check_connection(self) -> dict[str, Any]:
        """Verify live API connectivity without mutating records."""

    @abstractmethod
    def sync_contacts_and_notes(self, limit: int = 50) -> dict[str, Any]:
        """Pull contacts and RM notes from the external CRM into local SQLite."""

    @abstractmethod
    def push_lead_and_outreach(
        self,
        *,
        customer_id: str,
        recommended_product: str,
        offer_amount: float | None = None,
        conversion_probability_pct: int = 0,
        top_drivers: list[str] | None = None,
        outreach_message: str = "",
        compliance_status: str = "PASS",
        compliance_notes: str = "",
    ) -> dict[str, Any]:
        """Upsert Contact, create Deal, and log compliance-checked RM Note in external CRM."""

    @abstractmethod
    def seed_anchor_contacts(self, limit: int = 8) -> dict[str, Any]:
        """Push initial anchor banking customers into an empty external CRM sandbox."""
