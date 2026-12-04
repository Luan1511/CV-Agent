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


def pytest_collection_modifyitems(config, items):
    """Run tests that call real LLM or dataset APIs only when explicitly requested."""
    if os.getenv("CV_AGENT_LIVE_TESTS") == "1":
        return
    import pytest

    live = pytest.mark.skip(reason="Gọi API thật. Đặt CV_AGENT_LIVE_TESTS=1 và API key để chạy.")
    for item in items:
        if item.cls is not None and item.cls.__name__.endswith("Integration"):
            item.add_marker(live)
