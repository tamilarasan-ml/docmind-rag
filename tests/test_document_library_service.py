
from unittest.mock import MagicMock, call

import pytest

from document_library_service import DocumentLibraryService


@pytest.fixture
def service_dependencies():
    document_store = MagicMock()
    conversation_store = MagicMock()
    blob_store = MagicMock()

    document_store.create_document.return_value = {
        "status": "uploading"
    }

    document_store.update_document_status.side_effect = [
        {"status": "processing"},
        {"status": "ready"},
    ]

    document_store.save_document_chunks.return_value = 1

    conversation_store.get_or_create_conversation.return_value = {
        "conversation_id": "conversation-123"
    }

    blob_store.build_blob_name.return_value = "documents/test.pdf"

    original_chunks = [
        {
            "id": "chunk_0",
            "text": "Original document text",
            "page": 1,
        }
    ]

    safe_chunks = [
        {
            "id": "chunk_0",
            "text": "Sanitized document text",
            "page": 1,
        }
    ]

    embedded_chunks = [
        {
            **safe_chunks[0],
            "embedding": [0.1] * 1536,
        }
    ]

    processor = MagicMock(return_value=original_chunks)
    security_preparer = MagicMock(
        return_value={"chunks": safe_chunks}
    )
    embedder = MagicMock(return_value=embedded_chunks)

    service = DocumentLibraryService(
        document_store=document_store,
        conversation_store=conversation_store,
        blob_store=blob_store,
        processor=processor,
        security_preparer=security_preparer,
        embedder=embedder,
        embedding_model="test-embedding-deployment",
    )

    return {
        "service": service,
        "document_store": document_store,
        "conversation_store": conversation_store,
        "blob_store": blob_store,
        "processor": processor,
        "security_preparer": security_preparer,
        "embedder": embedder,
    }


class TestDocumentLibraryUpload:

    def test_upload_persists_document_and_creates_conversation(
        self, service_dependencies
    ):
        deps = service_dependencies

        result = deps["service"].upload_document(
            owner_user_id="user-123",
            filename="sample.pdf",
            pdf_bytes=b"%PDF-1.7 test content",
        )

        assert result["chunk_count"] == 1
        assert result["document"]["status"] == "ready"
        assert result["conversation"]["conversation_id"] == "conversation-123"

        deps["blob_store"].upload_pdf.assert_called_once()

        deps["processor"].assert_called_once_with(
            b"%PDF-1.7 test content"
        )

        deps["security_preparer"].assert_called_once()

        deps["embedder"].assert_called_once()

        deps["document_store"].save_document_chunks.assert_called_once()

        saved_chunks = (
            deps["document_store"]
            .save_document_chunks.call_args.kwargs["chunks"]
        )

        assert saved_chunks[0]["text"] == "Original document text"
        assert saved_chunks[0]["page"] == 1
        assert saved_chunks[0]["embedding"] == [0.1] * 1536

        deps["conversation_store"].get_or_create_conversation.assert_called_once()

        status_calls = (
            deps["document_store"].update_document_status.call_args_list
        )

        assert status_calls[0].args[2] == "processing"
        assert status_calls[1].args[2] == "ready"

    def test_processing_failure_marks_document_failed(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["processor"].side_effect = ValueError(
            "PDF processing failed"
        )

        deps["document_store"].get_document.return_value = {
            "status": "processing"
        }

        with pytest.raises(
            ValueError,
            match="PDF processing failed",
        ):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["blob_store"].upload_pdf.assert_called_once()

        deps["document_store"].update_document_status.assert_has_calls([
            call(
                deps["document_store"].create_document.call_args.kwargs[
                    "document_id"
                ],
                "user-123",
                "processing",
            ),
            call(
                deps["document_store"].create_document.call_args.kwargs[
                    "document_id"
                ],
                "user-123",
                "failed",
            ),
        ])

        deps["conversation_store"].get_or_create_conversation.assert_not_called()

    def test_blob_upload_failure_marks_document_failed(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["blob_store"].upload_pdf.side_effect = RuntimeError(
            "Blob upload failed"
        )

        deps["document_store"].get_document.return_value = {
            "status": "uploading"
        }

        with pytest.raises(RuntimeError, match="Blob upload failed"):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["blob_store"].upload_pdf.assert_called_once()

        deps["processor"].assert_not_called()
        deps["embedder"].assert_not_called()
        deps["document_store"].save_document_chunks.assert_not_called()

        status_calls = (
            deps["document_store"].update_document_status.call_args_list
        )

        assert status_calls[-1].args[2] == "failed"

    def test_embedding_failure_marks_document_failed(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["embedder"].side_effect = RuntimeError(
            "Embedding generation failed"
        )

        deps["document_store"].get_document.return_value = {
            "status": "processing"
        }

        with pytest.raises(
            RuntimeError,
            match="Embedding generation failed",
        ):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["blob_store"].upload_pdf.assert_called_once()
        deps["processor"].assert_called_once()
        deps["embedder"].assert_called_once()

        deps["document_store"].save_document_chunks.assert_not_called()

        status_calls = (
            deps["document_store"].update_document_status.call_args_list
        )

        assert status_calls[-1].args[2] == "failed"

    def test_chunk_persistence_failure_marks_document_failed(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].save_document_chunks.return_value = 0

        deps["document_store"].get_document.return_value = {
            "status": "processing"
        }

        with pytest.raises(
            RuntimeError,
            match="Document chunks could not be persisted",
        ):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["blob_store"].upload_pdf.assert_called_once()
        deps["processor"].assert_called_once()
        deps["embedder"].assert_called_once()
        deps["document_store"].save_document_chunks.assert_called_once()

        status_calls = (
            deps["document_store"].update_document_status.call_args_list
        )

        assert status_calls[-1].args[2] == "failed"

    def test_ready_document_can_recover_missing_conversation(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["conversation_store"].get_or_create_conversation.side_effect = [
            None,
            {
                "conversation_id": "conversation-123",
                "document_id": "document-123",
            },
        ]

        with pytest.raises(RuntimeError, match="Unable to create"):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="report.pdf",
                pdf_bytes=b"%PDF-1.4 test content",
            )

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "ready",
        }
        deps["document_store"].get_document_chunks.return_value = [
            {"id": "chunk_1", "text": "Test content", "page": 1,
            "embedding": [0.1] * 1536}
        ]
        deps["conversation_store"].get_messages.return_value = []

        result = deps["service"].open_document("document-123", "user-123")

        assert result["conversation"]["conversation_id"] == "conversation-123"
        assert result["messages"] == []
        assert deps["conversation_store"].get_or_create_conversation.call_count == 2.

    def test_rejects_missing_owner(self, service_dependencies):
        deps = service_dependencies

        with pytest.raises(ValueError, match="authenticated owner"):
            deps["service"].upload_document(
                owner_user_id="",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["document_store"].create_document.assert_not_called()

    def test_rejects_missing_embedding_configuration(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["service"].embedding_model = None

        with pytest.raises(ValueError, match="deployment"):
            deps["service"].upload_document(
                owner_user_id="user-123",
                filename="sample.pdf",
                pdf_bytes=b"%PDF-1.7 test content",
            )

        deps["document_store"].create_document.assert_not_called()

class TestDocumentLibraryOpen:

    def test_open_document_restores_chunks_and_conversation(
        self, service_dependencies
    ):
        deps = service_dependencies

        document_id = "document-123"
        owner_id = "user-123"

        document = {
            "document_id": document_id,
            "owner_user_id": owner_id,
            "status": "ready",
        }

        chunks = [
            {
                "id": "chunk_0",
                "text": "Persisted document text",
                "page": 1,
                "embedding": [0.1] * 1536,
            }
        ]

        conversation = {
            "conversation_id": "conversation-123"
        }

        messages = [
            {"role": "user", "content": "What is this document about?"},
            {"role": "assistant", "content": "It covers ..."},
        ]

        deps["document_store"].get_document.return_value = document
        deps["document_store"].get_document_chunks.return_value = chunks
        deps["conversation_store"].get_or_create_conversation.return_value = conversation
        deps["conversation_store"].get_messages.return_value = messages

        result = deps["service"].open_document(
            document_id,
            owner_id,
        )

        assert result["document"] == document
        assert result["chunks"] == chunks
        assert result["conversation"] == conversation
        assert result["messages"] == messages

        deps["document_store"].get_document.assert_called_once_with(
            document_id, owner_id
        )

        deps["document_store"].get_document_chunks.assert_called_once_with(
            document_id, owner_id
        )

        deps["conversation_store"].get_messages.assert_called_once_with(
            "conversation-123", owner_id
        )

    def test_returns_none_when_document_is_not_owned_or_found(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = None

        result = deps["service"].open_document(
            "document-123",
            "user-123",
        )

        assert result is None

        deps["document_store"].get_document_chunks.assert_not_called()
        deps["conversation_store"].get_or_create_conversation.assert_not_called()

    def test_rejects_document_that_is_not_ready(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = {
            "status": "processing"
        }

        with pytest.raises(ValueError, match="not ready"):
            deps["service"].open_document(
                "document-123",
                "user-123",
            )

        deps["document_store"].get_document_chunks.assert_not_called()

    def test_rejects_missing_document_identifier(
        self, service_dependencies
    ):
        deps = service_dependencies

        with pytest.raises(ValueError, match="document identifier"):
            deps["service"].open_document("", "user-123")

        deps["document_store"].get_document.assert_not_called()

    def test_rejects_missing_owner(
        self, service_dependencies
    ):
        deps = service_dependencies

        with pytest.raises(ValueError, match="authenticated owner"):
            deps["service"].open_document("document-123", "")

        deps["document_store"].get_document.assert_not_called()


class TestDocumentLibraryChat:

    def test_answer_and_save_persists_question_answer_and_citations(
        self, service_dependencies
    ):
        deps = service_dependencies

        sources = [
            {
                "id": "chunk_0",
                "page": 1,
                "text": "Payment processing information",
            }
        ]

        deps["service"].answerer = MagicMock(
            return_value=("Payment processing is explained.", sources)
        )

        deps["conversation_store"].add_message.side_effect = [
            {"role": "user", "content": "Explain payment processing."},
            {
                "role": "assistant",
                "content": "Payment processing is explained.",
                "citations": sources,
            },
        ]

        result = deps["service"].answer_and_save(
            conversation_id="conversation-123",
            owner_user_id="user-123",
            question="Explain payment processing.",
            embedded_chunks=[
                {
                    "id": "chunk_0",
                    "text": "Payment processing information",
                    "page": 1,
                    "embedding": [0.1] * 1536,
                }
            ],
        )

        assert result["answer"] == "Payment processing is explained."
        assert result["sources"] == sources
        assert result["assistant_message"]["citations"] == sources

        deps["service"].answerer.assert_called_once()

        assert deps["conversation_store"].add_message.call_count == 2

        first_call = deps["conversation_store"].add_message.call_args_list[0]
        second_call = deps["conversation_store"].add_message.call_args_list[1]

        assert first_call.kwargs["role"] == "user"
        assert first_call.kwargs["content"] == "Explain payment processing."

        assert second_call.kwargs["role"] == "assistant"
        assert second_call.kwargs["citations"] == sources

    def test_question_remains_saved_if_answer_generation_fails(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["service"].answerer = MagicMock(
            side_effect=RuntimeError("Model unavailable")
        )

        deps["conversation_store"].add_message.return_value = {
            "role": "user",
            "content": "Explain payment processing.",
        }

        with pytest.raises(RuntimeError, match="Model unavailable"):
            deps["service"].answer_and_save(
                conversation_id="conversation-123",
                owner_user_id="user-123",
                question="Explain payment processing.",
                embedded_chunks=[{"id": "chunk_0"}],
            )

        deps["conversation_store"].add_message.assert_called_once()

        assert (
            deps["conversation_store"]
            .add_message.call_args.kwargs["role"]
            == "user"
        )

    def test_rejects_empty_question(self, service_dependencies):
        deps = service_dependencies
        deps["service"].answerer = MagicMock()

        with pytest.raises(ValueError, match="question"):
            deps["service"].answer_and_save(
                conversation_id="conversation-123",
                owner_user_id="user-123",
                question=" ",
                embedded_chunks=[{"id": "chunk_0"}],
            )

        deps["conversation_store"].add_message.assert_not_called()
        deps["service"].answerer.assert_not_called()

    def test_rejects_missing_conversation(self, service_dependencies):
        deps = service_dependencies

        with pytest.raises(ValueError, match="conversation identifier"):
            deps["service"].answer_and_save(
                conversation_id="",
                owner_user_id="user-123",
                question="Explain payment processing.",
                embedded_chunks=[{"id": "chunk_0"}],
            )

        deps["conversation_store"].add_message.assert_not_called()

    def test_rejects_missing_document_chunks(self, service_dependencies):
        deps = service_dependencies

        with pytest.raises(ValueError, match="document chunks"):
            deps["service"].answer_and_save(
                conversation_id="conversation-123",
                owner_user_id="user-123",
                question="Explain payment processing.",
                embedded_chunks=[],
            )

        deps["conversation_store"].add_message.assert_not_called()


class TestDocumentLibraryDelete:

    def test_deletes_blob_before_database_records(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "ready",
        }

        deps["document_store"].update_document_status.return_value = {
            "status": "deleting"
        }

        deps["document_store"].delete_document_records.return_value = {
            "document_id": "document-123"
        }

        result = deps["service"].delete_document(
            "document-123",
            "user-123",
        )

        assert result is True

        deps["document_store"].update_document_status.assert_called_once_with(
            "document-123",
            "user-123",
            "deleting",
        )

        deps["blob_store"].delete_pdf.assert_called_once_with(
            "document-123"
        )

        deps["document_store"].delete_document_records.assert_called_once_with(
            "document-123",
            "user-123",
        )

    def test_returns_false_when_document_is_not_owned_or_found(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = None

        result = deps["service"].delete_document(
            "document-123",
            "user-123",
        )

        assert result is False

        deps["blob_store"].delete_pdf.assert_not_called()
        deps["document_store"].delete_document_records.assert_not_called()

    def test_blob_failure_preserves_database_records_for_retry(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "ready",
        }

        deps["blob_store"].delete_pdf.side_effect = RuntimeError(
            "Blob Storage unavailable"
        )

        with pytest.raises(RuntimeError, match="Blob Storage unavailable"):
            deps["service"].delete_document(
                "document-123",
                "user-123",
            )

        deps["document_store"].update_document_status.assert_called_once_with(
            "document-123",
            "user-123",
            "deleting",
        )

        deps["document_store"].delete_document_records.assert_not_called()

    def test_retries_document_already_marked_deleting(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "deleting",
        }

        deps["document_store"].delete_document_records.return_value = {
            "document_id": "document-123"
        }

        result = deps["service"].delete_document(
            "document-123",
            "user-123",
        )

        assert result is True

        deps["document_store"].update_document_status.assert_not_called()
        deps["blob_store"].delete_pdf.assert_called_once_with("document-123")
        deps["document_store"].delete_document_records.assert_called_once()

    def test_rejects_missing_document_identifier(
        self, service_dependencies
    ):
        deps = service_dependencies

        with pytest.raises(ValueError, match="document identifier"):
            deps["service"].delete_document("", "user-123")

        deps["document_store"].get_document.assert_not_called()

    def test_rejects_missing_owner(
        self, service_dependencies
    ):
        deps = service_dependencies

        with pytest.raises(ValueError, match="authenticated owner"):
            deps["service"].delete_document("document-123", "")

        deps["document_store"].get_document.assert_not_called()

    def test_rejects_database_cleanup_failure_after_blob_deletion(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "deleting",
        }

        deps["document_store"].delete_document_records.return_value = None

        with pytest.raises(RuntimeError, match="delete the document records"):
            deps["service"].delete_document(
                "document-123",
                "user-123",
            )

        deps["blob_store"].delete_pdf.assert_called_once_with("document-123")
        deps["document_store"].delete_document_records.assert_called_once()

class TestDocumentLibraryList:

    def test_lists_documents_for_authenticated_owner(self, service_dependencies):
        deps = service_dependencies
        expected_documents = [
            {"document_id": "doc-1", "filename": "report.pdf"},
            {"document_id": "doc-2", "filename": "design.pdf"},
        ]
        deps["document_store"].list_documents.return_value = expected_documents

        result = deps["service"].list_documents("user-123")

        assert result == expected_documents
        deps["document_store"].list_documents.assert_called_once_with("user-123")

    def test_returns_empty_list_when_no_documents_exist(self, service_dependencies):
        deps = service_dependencies
        deps["document_store"].list_documents.return_value = []

        result = deps["service"].list_documents("user-123")

        assert result == []
        deps["document_store"].list_documents.assert_called_once_with("user-123")

    @pytest.mark.parametrize("owner_user_id", [None, "", "   ", 123])
    def test_rejects_invalid_owner_identifier(
        self, service_dependencies, owner_user_id
    ):
        deps = service_dependencies

        with pytest.raises(ValueError, match="valid owner identifier"):
            deps["service"].list_documents(owner_user_id)

        deps["document_store"].list_documents.assert_not_called()

class TestDocumentLibraryRetry:

    def test_retries_failed_document_successfully(self, service_dependencies):
        deps = service_dependencies

        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "failed",
        }
        deps["blob_store"].download_pdf.return_value = (
            b"%PDF-1.7 test content"
        )

        result = deps["service"].retry_document(
            "document-123",
            "user-123",
        )

        assert result["document"]["status"] == "ready"
        assert result["conversation"]["conversation_id"] == "conversation-123"
        assert result["chunk_count"] == 1

        deps["blob_store"].download_pdf.assert_called_once_with(
            "document-123"
        )
        deps["processor"].assert_called_once()
        deps["security_preparer"].assert_called_once()
        deps["embedder"].assert_called_once()
        deps["document_store"].save_document_chunks.assert_called_once()

    def test_rejects_document_not_found_or_not_owned(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = None

        result = deps["service"].retry_document(
            "document-123",
            "user-123",
        )

        assert result is None
        deps["blob_store"].download_pdf.assert_not_called()

    def test_rejects_document_not_in_failed_state(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "ready",
        }

        with pytest.raises(ValueError, match="Only failed documents"):
            deps["service"].retry_document(
                "document-123",
                "user-123",
            )

        deps["blob_store"].download_pdf.assert_not_called()

    def test_missing_blob_preserves_failed_document(
        self, service_dependencies
    ):
        deps = service_dependencies
        deps["document_store"].get_document.return_value = {
            "document_id": "document-123",
            "status": "failed",
        }
        deps["blob_store"].download_pdf.return_value = None

        with pytest.raises(RuntimeError, match="original PDF is missing"):
            deps["service"].retry_document(
                "document-123",
                "user-123",
            )

        deps["document_store"].update_document_status.assert_not_called()
        deps["document_store"].save_document_chunks.assert_not_called()

    def test_processing_failure_returns_document_to_failed_state(
        self, service_dependencies
    ):
        deps = service_dependencies

        deps["document_store"].get_document.side_effect = [
            {"document_id": "document-123", "status": "failed"},
            {"document_id": "document-123", "status": "processing"},
        ]
        deps["blob_store"].download_pdf.return_value = (
            b"%PDF-1.7 test content"
        )
        deps["processor"].side_effect = RuntimeError("PDF processing failed")
        deps["document_store"].update_document_status.side_effect = [
            {"status": "processing"},
            {"status": "failed"},
        ]

        with pytest.raises(RuntimeError, match="PDF processing failed"):
            deps["service"].retry_document(
                "document-123",
                "user-123",
            )

        assert deps["document_store"].update_document_status.call_args_list == [
            call("document-123", "user-123", "processing"),
            call("document-123", "user-123", "failed"),
        ]
