
import pytest

from document_service_factory import (
    REQUIRED_SETTINGS,
    create_document_library_service,
    resolve_document_service_config,
)


def valid_config():
    return {
        "DOCMIND_DOCUMENT_DATABASE_URL": "postgresql://test:test@localhost/test",
        "DOCMIND_STORAGE_ACCOUNT_URL": "https://test.blob.core.windows.net",
        "DOCMIND_AZURE_TENANT_ID": "tenant-id",
        "DOCMIND_AZURE_CLIENT_ID": "client-id",
        "DOCMIND_AZURE_CLIENT_SECRET": "client-secret",
        "DOCMIND_STORAGE_CONTAINER": "docmind-user-documents",
    }


def test_resolve_config_from_environment():
    environ = valid_config()

    config = resolve_document_service_config(
        secrets={},
        environ=environ,
    )

    assert config == environ


def test_secrets_take_precedence_over_environment():
    secrets = {
        "DOCMIND_DOCUMENT_DATABASE_URL": "postgresql://secret/db",
    }
    environ = valid_config()

    config = resolve_document_service_config(
        secrets=secrets,
        environ=environ,
    )

    assert config["DOCMIND_DOCUMENT_DATABASE_URL"] == (
        "postgresql://secret/db"
    )


@pytest.mark.parametrize("missing_key", REQUIRED_SETTINGS)
def test_missing_required_setting_is_rejected(missing_key):
    config = valid_config()
    config.pop(missing_key)

    with pytest.raises(ValueError, match=missing_key):
        resolve_document_service_config(
            secrets={},
            environ=config,
        )


def test_default_container_name_is_used():
    config = valid_config()
    config.pop("DOCMIND_STORAGE_CONTAINER")

    resolved = resolve_document_service_config(
        secrets={},
        environ=config,
    )

    assert resolved["DOCMIND_STORAGE_CONTAINER"] == (
        "docmind-user-documents"
    )


def test_factory_initializes_all_resources():
    config = valid_config()
    calls = {}
    credential = object()

    class FakeResource:
        def __init__(self, name):
            self.name = name
            self.closed = False

        def close(self):
            self.closed = True

    def document_factory(**kwargs):
        calls["document"] = kwargs
        return FakeResource("document")

    def conversation_factory(**kwargs):
        calls["conversation"] = kwargs
        return FakeResource("conversation")

    def credential_factory(**kwargs):
        calls["credential"] = kwargs
        return credential

    def blob_factory(**kwargs):
        calls["blob"] = kwargs
        return FakeResource("blob")

    def service_factory(**kwargs):
        calls["service"] = kwargs
        return kwargs

    service = create_document_library_service(
        config,
        credential_factory=credential_factory,
        document_store_factory=document_factory,
        conversation_store_factory=conversation_factory,
        blob_store_factory=blob_factory,
        service_factory=service_factory,
    )

    assert calls["document"]["database_url"] == (
        config["DOCMIND_DOCUMENT_DATABASE_URL"]
    )
    assert calls["conversation"]["database_url"] == (
        config["DOCMIND_DOCUMENT_DATABASE_URL"]
    )
    assert calls["blob"]["account_url"] == (
        config["DOCMIND_STORAGE_ACCOUNT_URL"]
    )
    assert calls["blob"]["container_name"] == (
        config["DOCMIND_STORAGE_CONTAINER"]
    )
    assert calls["blob"]["credential"] is credential
    assert service["document_store"].name == "document"
    assert service["conversation_store"].name == "conversation"
    assert service["blob_store"].name == "blob"


def test_factory_closes_initialized_resources_when_creation_fails():
    config = valid_config()
    resources = []

    class FakeResource:
        def __init__(self):
            self.closed = False
            resources.append(self)

        def close(self):
            self.closed = True

    def document_factory(**kwargs):
        return FakeResource()

    def conversation_factory(**kwargs):
        return FakeResource()

    def credential_factory(**kwargs):
        return object()

    def blob_factory(**kwargs):
        raise RuntimeError("Simulated Blob initialization failure")

    with pytest.raises(
        RuntimeError,
        match="Simulated Blob initialization failure",
    ):
        create_document_library_service(
            config,
            credential_factory=credential_factory,
            document_store_factory=document_factory,
            conversation_store_factory=conversation_factory,
            blob_store_factory=blob_factory,
        )

    assert len(resources) == 2
    assert all(resource.closed for resource in resources)
