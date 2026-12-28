
"""DOCMIND private Azure Blob Storage service for uploaded PDFs."""

from uuid import UUID

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContentSettings


class DocumentBlobStore:
    """Upload, download and delete private DOCMIND PDF documents."""

    CONTENT_TYPE = "application/pdf"
    BLOB_PREFIX = "documents"

    def __init__(
        self,
        account_url: str,
        container_name: str,
        credential,
        service_client=None,
    ):
        if not isinstance(account_url, str) or not account_url.strip():
            raise ValueError("A valid Blob Storage account URL is required.")

        if not isinstance(container_name, str) or not container_name.strip():
            raise ValueError("A valid Blob container name is required.")

        if credential is None and service_client is None:
            raise ValueError("A Blob Storage credential is required.")

        self.service_client = service_client or BlobServiceClient(
            account_url=account_url,
            credential=credential,
        )

        self.credential = credential

        self.container_client = self.service_client.get_container_client(
            container_name
        )

    @classmethod
    def build_blob_name(cls, document_id: str) -> str:
        """Generate a deterministic, validated blob name from a document UUID."""

        try:
            validated_id = str(UUID(str(document_id)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid document identifier.") from exc

        return f"{cls.BLOB_PREFIX}/{validated_id}.pdf"

    @staticmethod
    def _validate_pdf(pdf_bytes: bytes) -> None:
        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise ValueError("PDF content must be non-empty bytes.")

        if b"%PDF-" not in pdf_bytes[:1024]:
            raise ValueError("The supplied content is not a valid PDF.")

    def upload_pdf(self, document_id: str, pdf_bytes: bytes) -> str:
        """Upload a PDF without overwriting an existing document."""

        blob_name = self.build_blob_name(document_id)
        self._validate_pdf(pdf_bytes)

        blob_client = self.container_client.get_blob_client(blob_name)

        blob_client.upload_blob(
            pdf_bytes,
            overwrite=False,
            content_settings=ContentSettings(
                content_type=self.CONTENT_TYPE
            ),
        )

        return blob_name

    def download_pdf(self, document_id: str) -> bytes | None:
        """Download a PDF. Return None if the blob does not exist."""

        blob_name = self.build_blob_name(document_id)
        blob_client = self.container_client.get_blob_client(blob_name)

        try:
            return blob_client.download_blob().readall()
        except ResourceNotFoundError:
            return None

    def delete_pdf(self, document_id: str) -> bool:
        """Delete a PDF. Return False if it does not exist."""

        blob_name = self.build_blob_name(document_id)
        blob_client = self.container_client.get_blob_client(blob_name)

        try:
            blob_client.delete_blob(delete_snapshots="include")
            return True
        except ResourceNotFoundError:
            return False

    def close(self) -> None:
        """Close the Blob service client and Azure credential."""

        try:
            if self.service_client is not None:
                self.service_client.close()
        finally:
            if self.credential is not None:
                self.credential.close()