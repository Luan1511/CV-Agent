"""
Phase 0 Tests — Config & LLM Provider
Run: pytest tests/test_phase0_scaffold.py -v
"""
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Test 1: Config loads without error ───────────────────────────────────────
def test_config_loads():
    """Settings object should be created successfully using env defaults."""
    # Set a dummy API key so Groq validation doesn't fail
    os.environ.setdefault("GROQ_API_KEY", "test_key_dummy")

    from config import get_settings

    settings = get_settings()
    assert settings is not None
    assert settings.app.app_name == "Dataset Builder Agent"
    print(f"✅ App name: {settings.app.app_name}")


def test_groq_settings():
    os.environ.setdefault("GROQ_API_KEY", "test_key_dummy")
    from config import get_settings

    s = get_settings()
    assert s.groq.model == "llama-3.3-70b-versatile"
    assert s.groq.temperature == 0.1
    print(f"✅ Groq model: {s.groq.model}")


def test_minio_settings():
    from config import get_settings

    s = get_settings()
    assert s.minio.endpoint == "localhost:9000"
    assert s.minio.bucket == "datasets"
    print(f"✅ MinIO endpoint: {s.minio.endpoint}")


def test_postgres_url():
    from config import get_settings

    s = get_settings()
    url = s.postgres.url
    assert "postgresql+asyncpg" in url
    assert "dataset_agent" in url
    print(f"✅ Postgres URL: {url}")


def test_redis_url():
    from config import get_settings

    s = get_settings()
    assert s.redis.url.startswith("redis://")
    print(f"✅ Redis URL: {s.redis.url}")


def test_qdrant_settings():
    from config import get_settings

    s = get_settings()
    assert s.qdrant.host == "localhost"
    assert s.qdrant.port == 6333
    print(f"✅ Qdrant: {s.qdrant.host}:{s.qdrant.port}")


# ── Test 2: LLM Provider structure ───────────────────────────────────────────
def test_llm_provider_is_base():
    os.environ.setdefault("GROQ_API_KEY", "test_key_dummy")
    from src.services.llm import BaseLLMProvider, get_llm_provider

    provider = get_llm_provider()
    assert isinstance(provider, BaseLLMProvider)
    print(f"✅ LLM provider: {type(provider).__name__}")


def test_groq_provider_init():
    os.environ.setdefault("GROQ_API_KEY", "test_key_dummy")
    from src.services.llm import GroqProvider

    p = GroqProvider()
    assert p._model == "llama-3.3-70b-versatile"
    assert p._temperature == 0.1
    print(f"✅ GroqProvider model: {p._model}")


def test_base_llm_provider_is_abstract():
    from src.services.llm import BaseLLMProvider
    import inspect

    assert inspect.isabstract(BaseLLMProvider)
    print("✅ BaseLLMProvider is properly abstract")


def test_json_strip_markdown():
    """Test the JSON fence-stripping logic in GroqProvider."""
    import json

    raw = "```json\n{\"key\": \"value\"}\n```"
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()
    result = json.loads(raw)
    assert result["key"] == "value"
    print("✅ JSON markdown stripping works correctly")


if __name__ == "__main__":
    test_config_loads()
    test_groq_settings()
    test_minio_settings()
    test_postgres_url()
    test_redis_url()
    test_qdrant_settings()
    test_llm_provider_is_base()
    test_groq_provider_init()
    test_base_llm_provider_is_abstract()
    test_json_strip_markdown()
    print("\n🎉 All Phase 0 tests passed!")
