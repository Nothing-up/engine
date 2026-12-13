"""Unified Nothing Up Factory engine: single HTTP/OpenAPI contract for Web, Mac, PC, and TUI."""

from __future__ import annotations

from nothingup.factory.capabilities import FACTORY_CAPABILITIES, get_capabilities
from nothingup.factory.client import FactoryClient
from nothingup.factory.hardware import probe_hardware
from nothingup.factory.server import create_app

__all__ = [
    "FACTORY_CAPABILITIES",
    "FactoryClient",
    "create_app",
    "get_capabilities",
    "probe_hardware",
]
