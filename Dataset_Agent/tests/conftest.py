"""
pytest conftest — shared fixtures and setup for all tests.
"""
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load real .env FIRST before any test imports config
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env", override=True)


def pytest_configure(config):
    """Clear lru_cache before test session so .env values are picked up fresh."""
    try:
        from config import get_settings
        get_settings.cache_clear()
    except Exception:
        pass
