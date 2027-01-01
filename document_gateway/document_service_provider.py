"""Create DOCMIND document services using the Function App identity."""

import os
import sys
from pathlib import Path

from azure.identity import ManagedIdentityCredential

# The existing DOCMIND service modules are in the repository's src folder.
GATEWAY_DIR = Path(__file__).resolve().parent
DEPLOYED_SRC_PATH = GATEWAY_DIR / "src"
REPOSITORY_SRC_PATH = GATEWAY_DIR.parent / "src"

SRC_PATH = str(
    DEPLOYED_SRC_PATH
    if DEPLOYED_SRC_PATH.is_dir()
    else REPOSITORY_SRC_PATH
)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from document_blob_store import DocumentBlobStore
from document_library_service import DocumentLibraryService
from postgres_conversation_store import PostgresConversationStore
from postgres_document_store import PostgresDocumentStore


def create_document_service():
    """Create the existing document service using managed identity."""

    database_url = os.environ.get("DOCMIND_DOCUMENT_DATABASE_URL")
    storage_account_url = os.environ.get("DOCMIND_STORAGE_ACCOUNT_URL")
    container_name = os.environ.get(
        "DOCMIND_STORAGE_CONTAINER",
        "docmind-user-documents",
    )

    if not database_url or not storage_account_url:
        raise RuntimeError(
            "Document gateway service configuration is incomplete."
        )

    credential = ManagedIdentityCredential()

    document_store = None
    conversation_store = None
    blob_store = None

    try:
        document_store = PostgresDocumentStore(
            database_url=database_url
        )

        conversation_store = PostgresConversationStore(
            database_url=database_url
        )

        blob_store = DocumentBlobStore(
            account_url=storage_account_url,
            container_name=container_name,
            credential=credential,
        )

        service = DocumentLibraryService(
            document_store=document_store,
            conversation_store=conversation_store,
            blob_store=blob_store,
        )

        return service

    except Exception:
        for resource in (
            blob_store,
            conversation_store,
            document_store,
            credential,
        ):
            if resource is not None:
                close = getattr(resource, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass

        raise
