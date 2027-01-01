
import pytest
from unittest.mock import MagicMock

from azure.core.exceptions import ResourceNotFoundError

from document_blob_store import DocumentBlobStore


@pytest.fixture
def blob_store():
    service_client = MagicMock()
    container_client = MagicMock()
    blob_client = MagicMock()

    service_client.get_container_client.return_value = container_client
    container_client.get_blob_client.return_value = blob_client

    store = DocumentBlobStore(
        account_url="https://example.blob.core.windows.net",
        container_name="docmind-user-documents",
        credential=MagicMock(),
        service_client=service_client,
    )

    return store, service_client, container_client, blob_client


@pytest.fixture
def valid_pdf():
    return b"%PDF-1.7\nDOCMIND test PDF content"


DOCUMENT_ID = "12345678-1234-5678-1234-567812345678"


def test_build_blob_name():
    result = DocumentBlobStore.build_blob_name(DOCUMENT_ID)

    assert result == f"documents/{DOCUMENT_ID}.pdf"


@pytest.mark.parametrize(
    "invalid_id",
    [
        "",
        "invalid",
        "../documents/file.pdf",
        None,
    ],
)
def test_build_blob_name_rejects_invalid_document_id(invalid_id):
    with pytest.raises(ValueError):
        DocumentBlobStore.build_blob_name(invalid_id)


def test_upload_pdf_success(blob_store, valid_pdf):
    store, _, container, blob = blob_store

    result = store.upload_pdf(DOCUMENT_ID, valid_pdf)

    assert result == f"documents/{DOCUMENT_ID}.pdf"

    container.get_blob_client.assert_called_once_with(
        f"documents/{DOCUMENT_ID}.pdf"
    )

    blob.upload_blob.assert_called_once()

    args, kwargs = blob.upload_blob.call_args

    assert args[0] == valid_pdf
    assert kwargs["overwrite"] is False
    assert kwargs["content_settings"].content_type == "application/pdf"


@pytest.mark.parametrize(
    "invalid_content",
    [
        b"",
        b"not a PDF",
        b"Some text without a PDF signature",
    ],
)
def test_upload_pdf_rejects_invalid_content(
    blob_store,
    invalid_content,
):
    store, _, container, blob = blob_store

    with pytest.raises(ValueError):
        store.upload_pdf(DOCUMENT_ID, invalid_content)

    container.get_blob_client.assert_not_called()
    blob.upload_blob.assert_not_called()


def test_upload_pdf_does_not_overwrite_existing_blob(
    blob_store,
    valid_pdf,
):
    store, _, _, blob = blob_store

    store.upload_pdf(DOCUMENT_ID, valid_pdf)

    assert blob.upload_blob.call_args.kwargs["overwrite"] is False


def test_download_pdf_success(blob_store, valid_pdf):
    store, _, _, blob = blob_store

    blob.download_blob.return_value.readall.return_value = valid_pdf

    result = store.download_pdf(DOCUMENT_ID)

    assert result == valid_pdf

    blob.download_blob.assert_called_once()
    blob.download_blob.return_value.readall.assert_called_once()


def test_download_pdf_missing_blob(blob_store):
    store, _, _, blob = blob_store

    blob.download_blob.side_effect = ResourceNotFoundError(
        "Blob not found"
    )

    result = store.download_pdf(DOCUMENT_ID)

    assert result is None


def test_delete_pdf_success(blob_store):
    store, _, _, blob = blob_store

    result = store.delete_pdf(DOCUMENT_ID)

    assert result is True

    blob.delete_blob.assert_called_once_with(
        delete_snapshots="include"
    )


def test_delete_pdf_missing_blob(blob_store):
    store, _, _, blob = blob_store

    blob.delete_blob.side_effect = ResourceNotFoundError(
        "Blob not found"
    )

    result = store.delete_pdf(DOCUMENT_ID)

    assert result is False


def test_close_closes_service_client(blob_store):
    store, service_client, _, _ = blob_store

    store.close()

    service_client.close.assert_called_once()
