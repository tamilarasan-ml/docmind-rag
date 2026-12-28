
import hashlib
import os
from uuid import uuid4

from document_chat import answer_uploaded_document
from document_embeddings import embed_document_chunks
from document_processor import process_uploaded_pdf
from document_security import prepare_safe_evidence
from document_blob_store import DocumentBlobStore
from postgres_document_store import PostgresDocumentStore
from postgres_conversation_store import PostgresConversationStore

class DocumentLibraryService:
    """Orchestrates persistent document processing and storage."""

    def __init__(
        self,
        document_store=None,
        conversation_store=None,
        blob_store=None,
        processor=None,
        security_preparer=None,
        embedder=None,
        answerer=None,
        embedding_model=None,
    ):
        self.document_store = document_store
        self.conversation_store = conversation_store
        self.blob_store = blob_store

        self.processor = processor or process_uploaded_pdf
        self.security_preparer = (
            security_preparer or prepare_safe_evidence
        )
        self.embedder = embedder or embed_document_chunks
        self.answerer = answerer or answer_uploaded_document

        self.embedding_model = (
            embedding_model
            or os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        )

    def delete_document(self, document_id, owner_user_id):
        """Safely delete an owned document and its conversation."""

        if not document_id:
            raise ValueError("A document identifier is required.")

        if not owner_user_id:
            raise ValueError("An authenticated owner is required.")

        # 1. Verify ownership and current lifecycle state.
        document = self.document_store.get_document(
            document_id,
            owner_user_id,
        )

        if document is None:
            return False

        status = document.get("status")

        # 2. Mark for deletion, unless a previous attempt already did so.
        if status != "deleting":
            updated = self.document_store.update_document_status(
                document_id,
                owner_user_id,
                "deleting",
            )

            if updated is None:
                raise RuntimeError("Unable to mark the document for deletion.")

        # 3. Delete the Blob first.
        # False means the Blob is already absent, which is safe on retry.
        self.blob_store.delete_pdf(document_id)

        # 4. Remove database records only after Blob deletion succeeds.
        deleted = self.document_store.delete_document_records(
            document_id,
            owner_user_id,
        )

        if deleted is None:
            raise RuntimeError("Unable to delete the document records.")

        return True

    def add_user_message(self, conversation_id, owner_user_id, question):
        """Persist a user's question in the document conversation."""

        if not question or not question.strip():
            raise ValueError("The question cannot be empty.")

        return self.conversation_store.add_message(
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            role="user",
            content=question.strip(),
            citations=[],
        )

    def answer_and_save(
        self,
        conversation_id,
        owner_user_id,
        question,
        embedded_chunks,
        top_k=3,
    ):
        """Save the question, generate a grounded answer, and persist it."""

        if not conversation_id:
            raise ValueError("A conversation identifier is required.")

        if not owner_user_id:
            raise ValueError("An authenticated owner is required.")

        if not question or not question.strip():
            raise ValueError("The question cannot be empty.")

        if not embedded_chunks:
            raise ValueError("No document chunks are available.")

        # Persist the user message before generating the answer.
        user_message = self.add_user_message(
            conversation_id,
            owner_user_id,
            question,
        )

        if user_message is None:
            raise RuntimeError("Unable to save the user message.")

        # Reuse the existing DOCMIND document-specific RAG pipeline.
        answer, sources = self.answerer(
            question.strip(),
            embedded_chunks,
            top_k=top_k,
        )

        # Persist the answer and its citation/source metadata.
        assistant_message = self.conversation_store.add_message(
            conversation_id=conversation_id,
            owner_user_id=owner_user_id,
            role="assistant",
            content=answer,
            citations=sources or [],
        )

        if assistant_message is None:
            raise RuntimeError("Unable to save the assistant response.")

        return {
            "user_message": user_message,
            "assistant_message": assistant_message,
            "answer": answer,
            "sources": sources,
        }

    def open_document(self, document_id, owner_user_id):
        """Reopen an owned document and restore its conversation."""

        if not document_id:
            raise ValueError("A document identifier is required.")

        if not owner_user_id:
            raise ValueError("An authenticated owner is required.")

        # 1. Verify document ownership and availability.
        document = self.document_store.get_document(
            document_id,
            owner_user_id,
        )

        if document is None:
            return None

        if document.get("status") != "ready":
            raise ValueError("The document is not ready to open.")

        # 2. Restore persisted chunks and embeddings.
        chunks = self.document_store.get_document_chunks(
            document_id,
            owner_user_id,
        )

        if chunks is None:
            raise RuntimeError("Unable to load document chunks.")

        # 3. Retrieve or create the document's conversation.
        conversation = self.conversation_store.get_or_create_conversation(
            document_id,
            owner_user_id,
        )

        if conversation is None:
            raise RuntimeError("Unable to load the document conversation.")

        # 4. Restore the saved conversation history.
        messages = self.conversation_store.get_messages(
            conversation["conversation_id"],
            owner_user_id,
        )

        return {
            "document": document,
            "chunks": chunks,
            "conversation": conversation,
            "messages": messages,
        }

    def list_documents(self, owner_user_id):
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("A valid owner identifier is required.")

        return self.document_store.list_documents(owner_user_id.strip())

    def retry_document(self, document_id, owner_user_id):
        """Retry processing an owned document in failed state."""

        if not document_id:
            raise ValueError("A document identifier is required.")

        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("An authenticated owner is required.")

        if not self.embedding_model:
            raise ValueError("The embedding deployment is not configured.")

        owner_user_id = owner_user_id.strip()

        # 1. Verify ownership and lifecycle state.
        document = self.document_store.get_document(
            document_id,
            owner_user_id,
        )

        if document is None:
            return None

        if document.get("status") != "failed":
            raise ValueError("Only failed documents can be retried.")

        # 2. Retrieve the original PDF.
        pdf_bytes = self.blob_store.download_pdf(document_id)

        if pdf_bytes is None:
            raise RuntimeError("The original PDF is missing from Blob Storage.")

        # 3. Transition failed -> processing.
        updated = self.document_store.update_document_status(
            document_id,
            owner_user_id,
            "processing",
        )

        if updated is None:
            raise RuntimeError("Unable to restart document processing.")

        try:
            # 4. Reuse the existing DOCMIND processing pipeline.
            original_chunks = self.processor(pdf_bytes)

            security_result = self.security_preparer(original_chunks)
            safe_chunks = security_result["chunks"]

            embedded_safe_chunks = self.embedder(safe_chunks)

            if len(original_chunks) != len(embedded_safe_chunks):
                raise ValueError("Embedding count does not match chunk count.")

            embedded_original_chunks = []

            for original, embedded in zip(
                original_chunks,
                embedded_safe_chunks,
            ):
                if (
                    original.get("id") != embedded.get("id")
                    or original.get("page") != embedded.get("page")
                ):
                    raise ValueError(
                        "Original and embedded chunk alignment failed."
                    )

                embedded_original_chunks.append({
                    **original,
                    "embedding": embedded["embedding"],
                })

            # 5. Persist chunks.
            saved_count = self.document_store.save_document_chunks(
                document_id=document_id,
                owner_user_id=owner_user_id,
                chunks=embedded_original_chunks,
                embedding_model=self.embedding_model,
            )

            if saved_count != len(embedded_original_chunks):
                raise RuntimeError("Document chunks could not be persisted.")

            # 6. Mark the document ready.
            ready_document = self.document_store.update_document_status(
                document_id,
                owner_user_id,
                "ready",
            )

            if ready_document is None:
                raise RuntimeError("Unable to mark the document as ready.")

            # 7. Ensure its conversation exists.
            conversation = self.conversation_store.get_or_create_conversation(
                document_id,
                owner_user_id,
            )

            if conversation is None:
                raise RuntimeError(
                    "Unable to create the document conversation."
                )

            return {
                "document": ready_document,
                "conversation": conversation,
                "chunk_count": saved_count,
            }

        except Exception:
            # Preserve the document and Blob for another recovery attempt.
            try:
                current = self.document_store.get_document(
                    document_id,
                    owner_user_id,
                )

                if current is not None and current.get("status") == "processing":
                    self.document_store.update_document_status(
                        document_id,
                        owner_user_id,
                        "failed",
                    )
            except Exception:
                pass

            raise

    def upload_document(self, owner_user_id, filename, pdf_bytes):
        """Persist a PDF and its embedded chunks."""

        if not owner_user_id:
            raise ValueError("An authenticated owner is required.")

        if not filename or not filename.strip():
            raise ValueError("A document filename is required.")

        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise ValueError("The uploaded PDF is empty.")

        if not self.embedding_model:
            raise ValueError("The embedding deployment is not configured.")

        document_id = str(uuid4())
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        blob_name = self.blob_store.build_blob_name(document_id)

        document = self.document_store.create_document(
            owner_user_id=owner_user_id,
            filename=filename,
            sha256=sha256,
            blob_name=blob_name,
            size_bytes=len(pdf_bytes),
            mime_type="application/pdf",
            document_id=document_id,
        )

        if document is None:
            raise RuntimeError("Unable to create the document record.")

        blob_uploaded = False

        try:
            self.blob_store.upload_pdf(document_id, pdf_bytes)
            blob_uploaded = True

            document = self.document_store.update_document_status(
                document_id,
                owner_user_id,
                "processing",
            )

            if document is None:
                raise RuntimeError("Unable to update document status.")

            original_chunks = self.processor(pdf_bytes)

            security_result = self.security_preparer(original_chunks)
            safe_chunks = security_result["chunks"]

            embedded_safe_chunks = self.embedder(safe_chunks)

            if len(original_chunks) != len(embedded_safe_chunks):
                raise ValueError("Embedding count does not match chunk count.")

            # Retain original source text while attaching the embeddings
            # generated from the security-prepared chunks.
            embedded_original_chunks = []

            for original, embedded in zip(
                original_chunks,
                embedded_safe_chunks,
            ):
                if (
                    original.get("id") != embedded.get("id")
                    or original.get("page") != embedded.get("page")
                ):
                    raise ValueError(
                        "Original and embedded chunk alignment failed."
                    )

                embedded_original_chunks.append({
                    **original,
                    "embedding": embedded["embedding"],
                })

            saved_count = self.document_store.save_document_chunks(
                document_id=document_id,
                owner_user_id=owner_user_id,
                chunks=embedded_original_chunks,
                embedding_model=self.embedding_model,
            )

            if saved_count != len(embedded_original_chunks):
                raise RuntimeError("Document chunks could not be persisted.")

            document = self.document_store.update_document_status(
                document_id,
                owner_user_id,
                "ready",
            )

            if document is None:
                raise RuntimeError("Unable to mark the document as ready.")

            conversation = (
                self.conversation_store.get_or_create_conversation(
                    document_id,
                    owner_user_id,
                )
            )

            if conversation is None:
                raise RuntimeError("Unable to create the document conversation.")

            return {
                "document": document,
                "conversation": conversation,
                "chunk_count": saved_count,
            }

        except Exception:
            # Preserve the record and any uploaded Blob for recovery.
            # Do not silently delete user data after a processing failure.
            try:
                current = self.document_store.get_document(
                    document_id,
                    owner_user_id,
                )

                if current is not None and current.get("status") in (
                    "uploading",
                    "processing",
                ):
                    self.document_store.update_document_status(
                        document_id,
                        owner_user_id,
                        "failed",
                    )
            except Exception:
                pass

            raise
    def close(self):
        """Close all underlying document-management resources."""

        for resource in (
            self.blob_store,
            self.conversation_store,
            self.document_store,
        ):
            if resource is not None:
                close = getattr(resource, "close", None)
                if callable(close):
                    close()
