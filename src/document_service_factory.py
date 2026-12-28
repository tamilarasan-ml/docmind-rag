"""Factory for DOCMIND persistent document-management services."""

import os

from azure.identity import ClientSecretCredential

from document_blob_store import DocumentBlobStore
from document_library_service import DocumentLibraryService
from postgres_conversation_store import PostgresConversationStore
from postgres_document_store import PostgresDocumentStore


REQUIRED_SETTINGS = (
    "DOCMIND_DOCUMENT_DATABASE_URL",
    "DOCMIND_STORAGE_ACCOUNT_URL",
    "DOCMIND_AZURE_TENANT_ID",
    "DOCMIND_AZURE_CLIENT_ID",
    "DOCMIND_AZURE_CLIENT_SECRET",
)


def resolve_document_service_config(secrets=None, environ=None):
    """Resolve document-service settings from Secrets or environment."""

    secrets = secrets or {}
    environ = environ or os.environ

    config = {}

    for key in REQUIRED_SETTINGS:
        value = secrets.get(key) or environ.get(key)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} is required.")

        config[key] = value.strip()

    config["DOCMIND_STORAGE_CONTAINER"] = (
        secrets.get("DOCMIND_STORAGE_CONTAINER")
        or environ.get("DOCMIND_STORAGE_CONTAINER")
        or "docmind-user-documents"
    )

    return config


def create_document_library_service(
    config,
    credential_factory=ClientSecretCredential,
    document_store_factory=PostgresDocumentStore,
    conversation_store_factory=PostgresConversationStore,
    blob_store_factory=DocumentBlobStore,
    service_factory=DocumentLibraryService,
):
    """Create the document service and its underlying resources."""

    document_store = None
    conversation_store = None
    blob_store = None
    credential = None

    try:
        database_url = config["DOCMIND_DOCUMENT_DATABASE_URL"]

        document_store = document_store_factory(
            database_url=database_url
        )

        conversation_store = conversation_store_factory(
            database_url=database_url
        )

        credential = credential_factory(
            tenant_id=config["DOCMIND_AZURE_TENANT_ID"],
            client_id=config["DOCMIND_AZURE_CLIENT_ID"],
            client_secret=config["DOCMIND_AZURE_CLIENT_SECRET"],
        )

        blob_store = blob_store_factory(
            account_url=config["DOCMIND_STORAGE_ACCOUNT_URL"],
            container_name=config["DOCMIND_STORAGE_CONTAINER"],
            credential=credential,
        )

        return service_factory(
            document_store=document_store,
            conversation_store=conversation_store,
            blob_store=blob_store,
        )

    except Exception:
        for resource in (
            blob_store,
            conversation_store,
            document_store,
        ):
            if resource is not None:
                close = getattr(resource, "close", None)

                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

        raise

        if blob_store is None and credential is not None:
            try:
                credential.close()
            except Exception:
                pass