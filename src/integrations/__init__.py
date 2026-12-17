"""Pluggable CRM connectors (HubSpot CRM v3 and abstract base)."""

from src.integrations.base import CRMConnector
from src.integrations.hubspot import HubSpotCRMConnector

__all__ = ["CRMConnector", "HubSpotCRMConnector"]
