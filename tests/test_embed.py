
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def embed_module(monkeypatch):
    """Load embed with isolated configuration and a mocked Azure client."""
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", raising=False)

    # Prevent the real .env file from populating test environment variables.
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *args, **kwargs: None)

    fake_streamlit = MagicMock()
    fake_streamlit.secrets = {}

    monkeypatch.setitem(sys.modules, "streamlit", fake_streamlit)

    sys.modules.pop("embed", None)
    module = importlib.import_module("embed")

    yield module, fake_streamlit

    sys.modules.pop("embed", None)



def test_environment_variable_has_priority(embed_module, monkeypatch):
    module, fake_streamlit = embed_module

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://env.example.com")
    fake_streamlit.secrets = {
        "AZURE_OPENAI_ENDPOINT": "https://secrets.example.com"
    }

    assert module._get_config_value("AZURE_OPENAI_ENDPOINT") == (
        "https://env.example.com"
    )


def test_streamlit_secrets_fallback(embed_module):
    module, fake_streamlit = embed_module

    fake_streamlit.secrets = {
        "AZURE_OPENAI_ENDPOINT": "https://secrets.example.com"
    }

    assert module._get_config_value("AZURE_OPENAI_ENDPOINT") == (
        "https://secrets.example.com"
    )


def test_missing_required_configuration_raises_clear_error(embed_module):
    module, _ = embed_module

    with pytest.raises(
        ValueError,
        match="Required Azure OpenAI configuration is missing"
    ):
        module._get_required_config("AZURE_OPENAI_ENDPOINT")


def test_client_is_created_lazily_and_cached(embed_module, monkeypatch):
    module, _ = embed_module

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://env.example.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

    fake_client = MagicMock()
    azure_client_mock = MagicMock(return_value=fake_client)

    monkeypatch.setattr(module, "AzureOpenAI", azure_client_mock)

    module._get_client.cache_clear()

    first = module._get_client()
    second = module._get_client()

    assert first is fake_client
    assert second is fake_client
    azure_client_mock.assert_called_once_with(
        azure_endpoint="https://env.example.com",
        api_key="test-key",
        api_version="2024-10-21",
    )


def test_get_embedding_uses_configured_deployment(embed_module, monkeypatch):
    module, _ = embed_module

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://env.example.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "test-embedding")

    expected_embedding = [0.1, 0.2, 0.3]
    fake_client = MagicMock()
    fake_client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=expected_embedding)]
    )

    monkeypatch.setattr(module, "_get_client", lambda: fake_client)

    result = module.get_embedding("Test document text")

    assert result == expected_embedding
    fake_client.embeddings.create.assert_called_once_with(
        model="test-embedding",
        input="Test document text",
    )


def test_get_embeddings_rejects_empty_input(embed_module):
    module, _ = embed_module

    with pytest.raises(ValueError, match="No texts provided"):
        module.get_embeddings([])


def test_get_embeddings_uses_configured_deployment(embed_module, monkeypatch):
    module, _ = embed_module

    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "test-embedding")

    expected_data = [
        SimpleNamespace(index=0, embedding=[0.1, 0.2]),
        SimpleNamespace(index=1, embedding=[0.3, 0.4]),
    ]

    fake_client = MagicMock()
    fake_client.embeddings.create.return_value = SimpleNamespace(
        data=expected_data
    )

    monkeypatch.setattr(module, "_get_client", lambda: fake_client)

    result = module.get_embeddings(["First text", "Second text"])

    assert result == expected_data
    fake_client.embeddings.create.assert_called_once_with(
        model="test-embedding",
        input=["First text", "Second text"],
    )
