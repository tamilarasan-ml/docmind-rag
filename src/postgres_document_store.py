
"""PostgreSQL persistence for DOCMIND document management."""

import math
import os
import struct
from uuid import UUID, uuid4

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class PostgresDocumentStore:
    """Manages database connectivity for persistent documents."""

    DEFAULT_MIN_POOL_SIZE = 1
    DEFAULT_MAX_POOL_SIZE = 5
    DEFAULT_TIMEOUT = 10

    MAX_DOCUMENT_CHUNKS = 100
    EMBEDDING_DIMENSIONS = 1536
    EMBEDDING_ENCODING = "float32-le"

    def __init__(
        self,
        database_url=None,
        min_size=DEFAULT_MIN_POOL_SIZE,
        max_size=DEFAULT_MAX_POOL_SIZE,
        timeout=DEFAULT_TIMEOUT,
    ):
        database_url = (
            database_url
            or os.getenv("DOCMIND_DOCUMENT_DATABASE_URL")
        )

        if not database_url or not database_url.strip():
            raise ValueError(
                "DOCMIND_DOCUMENT_DATABASE_URL is required."
            )

        if not database_url.startswith(
            ("postgresql://", "postgres://")
        ):
            raise ValueError(
                "A valid PostgreSQL database URL is required."
            )

        if (
            not isinstance(min_size, int)
            or isinstance(min_size, bool)
            or min_size < 1
        ):
            raise ValueError(
                "min_size must be an integer greater than zero."
            )

        if (
            not isinstance(max_size, int)
            or isinstance(max_size, bool)
            or max_size < min_size
        ):
            raise ValueError(
                "max_size must be an integer greater than or equal to min_size."
            )

        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            raise ValueError(
                "timeout must be greater than zero."
            )

        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            kwargs={"row_factory": dict_row},
            open=True,
        )

    def create_document(
        self,
        owner_user_id,
        filename,
        sha256,
        blob_name,
        size_bytes,
        mime_type="application/pdf",
        document_id=None,
    ):
        """Create a document record before uploading its PDF.

        Accepts an optional document UUID so the same identifier
        can be shared between PostgreSQL and Azure Blob Storage.
        """

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        if not filename or not filename.strip():
            raise ValueError("filename is required.")

        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(c not in "0123456789abcdef" for c in sha256)
        ):
            raise ValueError("sha256 must be a lowercase SHA-256 hash.")

        if not blob_name or not blob_name.strip():
            raise ValueError("blob_name is required.")

        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes <= 0
        ):
            raise ValueError("size_bytes must be a positive integer.")

        if mime_type != "application/pdf":
            raise ValueError("Only application/pdf is supported.")

        if document_id is None:
            document_id = uuid4()
        else:
            try:
                document_id = UUID(str(document_id))
            except (ValueError, TypeError, AttributeError):
                raise ValueError("Invalid document identifier.") from None

        query = """
            INSERT INTO docmind_documents.documents (
                document_id,
                owner_user_id,
                filename,
                sha256,
                blob_name,
                mime_type,
                size_bytes,
                status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'uploading')
            RETURNING *;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (
                        document_id,
                        owner_user_id,
                        filename,
                        sha256,
                        blob_name,
                        mime_type,
                        size_bytes,
                    ),
                )
                document = cursor.fetchone()

        return document


    def update_document_status(
        self,
        document_id,
        owner_user_id,
        new_status,
    ):
        """Update document status using owner-scoped lifecycle rules."""

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        allowed_transitions = {
            "uploading": {"processing", "failed", "deleting"},
            "processing": {"ready", "failed", "deleting"},
            "ready": {"deleting"},
            "failed": {"processing", "deleting"},
            "deleting": {"deleted"},
            "deleted": set(),
        }

        if new_status not in allowed_transitions:
            raise ValueError("Invalid document status.")

        query = """
            SELECT status
            FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
            FOR UPDATE;
        """

        update_query = """
            UPDATE docmind_documents.documents
            SET status = %s,
                updated_at = CURRENT_TIMESTAMP,
                deleted_at = CASE
                    WHEN %s = 'deleted' THEN CURRENT_TIMESTAMP
                    ELSE deleted_at
                END
            WHERE document_id = %s
              AND owner_user_id = %s
            RETURNING *;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (document_id, owner_user_id),
                )
                document = cursor.fetchone()

                if document is None:
                    return None

                current_status = document["status"]

                if new_status not in allowed_transitions[current_status]:
                    raise ValueError(
                        f"Invalid document status transition: "
                        f"{current_status} -> {new_status}"
                    )

                cursor.execute(
                    update_query,
                    (
                        new_status,
                        new_status,
                        document_id,
                        owner_user_id,
                    ),
                )

                return cursor.fetchone()

    def list_documents(self, owner_user_id, status=None):
        """List documents belonging to one user, newest first.

        Deleted documents are excluded from the normal document list.
        An optional lifecycle status can narrow the results.
        """

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        allowed_statuses = {
            "uploading",
            "processing",
            "ready",
            "failed",
            "deleting",
            "deleted",
        }

        if status is not None and status not in allowed_statuses:
            raise ValueError("Invalid document status.")

        query = """
            SELECT *
            FROM docmind_documents.documents
            WHERE owner_user_id = %s
              AND status <> 'deleted'
        """

        params = [owner_user_id]

        if status is not None:
            query += " AND status = %s"
            params.append(status)

        query += " ORDER BY created_at DESC;"

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, tuple(params))
                return cursor.fetchall()

    def get_document(self, document_id, owner_user_id):
        """Retrieve one non-deleted document belonging to its owner."""

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        query = """
            SELECT *
            FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
              AND status <> 'deleted'
            LIMIT 1;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (document_id, owner_user_id),
                )
                return cursor.fetchone()

    def get_document_chunks(self, document_id, owner_user_id):
        """Load an owned, ready document's chunks and decode embeddings.

        Returns chunks in the existing DOCMIND RAG format.
        Returns None if the document is not owned by the user
        or is not ready.
        """

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        document_query = """
            SELECT status
            FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
            LIMIT 1;
        """

        chunks_query = """
            SELECT
                chunk_key,
                chunk_text,
                page_number,
                chunk_order,
                embedding,
                embedding_dimensions,
                embedding_encoding
            FROM docmind_documents.document_chunks
            WHERE document_id = %s
              AND owner_user_id = %s
            ORDER BY chunk_order ASC;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    document_query,
                    (document_id, owner_user_id),
                )
                document = cursor.fetchone()

                if document is None:
                    return None

                if document["status"] != "ready":
                    return None

                cursor.execute(
                    chunks_query,
                    (document_id, owner_user_id),
                )
                stored_chunks = cursor.fetchall()

        embedded_chunks = []

        for chunk in stored_chunks:
            dimensions = chunk["embedding_dimensions"]
            encoding = chunk["embedding_encoding"]
            embedding_bytes = chunk["embedding"]

            if (
                not isinstance(dimensions, int)
                or dimensions != self.EMBEDDING_DIMENSIONS
            ):
                raise ValueError(
                    "Stored document embedding dimensions are invalid."
                )

            if encoding != self.EMBEDDING_ENCODING:
                raise ValueError(
                    "Unsupported document embedding encoding."
                )

            if (
                not isinstance(embedding_bytes, (bytes, bytearray, memoryview))
                or len(embedding_bytes) != dimensions * 4
            ):
                raise ValueError(
                    "Stored document embedding data is invalid."
                )

            embedding = list(
                struct.unpack(
                    f"<{dimensions}f",
                    bytes(embedding_bytes),
                )
            )

            if (
                not all(math.isfinite(value) for value in embedding)
                or not any(value != 0.0 for value in embedding)
            ):
                raise ValueError(
                    "Stored document embedding contains invalid values."
                )

            embedded_chunks.append({
                "id": chunk["chunk_key"],
                "text": chunk["chunk_text"],
                "page": chunk["page_number"],
                "embedding": embedding,
            })

        return embedded_chunks

    def save_document_chunks(
        self,
        document_id,
        owner_user_id,
        chunks,
        embedding_model,
    ):
        """Persist embedded chunks atomically for an owned document."""

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        if not embedding_model or not embedding_model.strip():
            raise ValueError("embedding_model is required.")

        if not isinstance(chunks, (list, tuple)) or not chunks:
            raise ValueError("No document chunks were provided.")

        if len(chunks) > 100:
            raise ValueError("The document exceeds the 100-chunk limit.")

        prepared_chunks = []
        seen_keys = set()

        for chunk_order, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError("Each document chunk must be a dictionary.")

            chunk_key = chunk.get("id")
            chunk_text = chunk.get("text")
            page_number = chunk.get("page")
            embedding = chunk.get("embedding")

            if not isinstance(chunk_key, str) or not chunk_key.strip():
                raise ValueError("Every chunk must have a valid id.")

            if chunk_key in seen_keys:
                raise ValueError("Duplicate chunk IDs are not allowed.")

            seen_keys.add(chunk_key)

            if not isinstance(chunk_text, str) or not chunk_text.strip():
                raise ValueError("Every chunk must contain text.")

            if (
                not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
            ):
                raise ValueError("Chunk page numbers must be positive integers.")

            if embedding is None or len(embedding) != 1536:
                raise ValueError(
                    "Every embedding must contain exactly 1536 values."
                )

            values = []

            for value in embedding:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("Embedding contains invalid numerical values.")

                if not math.isfinite(value):
                    raise ValueError("Embedding contains non-finite values.")

                values.append(value)

            if not any(value != 0 for value in values):
                raise ValueError("Embedding vector cannot contain only zeros.")

            try:
                embedding_bytes = struct.pack("<1536f", *values)
            except (OverflowError, struct.error) as exc:
                raise ValueError(
                    "Embedding cannot be represented as float32."
                ) from exc

            prepared_chunks.append((
                chunk_key,
                chunk_text,
                page_number,
                chunk_order,
                embedding_bytes,
                1536,
            ))

        insert_query = """
            INSERT INTO docmind_documents.document_chunks (
                document_id,
                owner_user_id,
                chunk_key,
                chunk_text,
                page_number,
                chunk_order,
                embedding,
                embedding_dimensions
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT status
                    FROM docmind_documents.documents
                    WHERE document_id = %s
                      AND owner_user_id = %s
                    FOR UPDATE;
                    """,
                    (document_id, owner_user_id),
                )

                document = cursor.fetchone()

                if document is None:
                    return None

                if document["status"] != "processing":
                    raise ValueError(
                        "Document must be in processing status "
                        "before saving chunks."
                    )

                cursor.execute(
                    """
                    DELETE FROM docmind_documents.document_chunks
                    WHERE document_id = %s
                      AND owner_user_id = %s;
                    """,
                    (document_id, owner_user_id),
                )

                cursor.executemany(
                    insert_query,
                    [
                        (document_id, owner_user_id, *chunk)
                        for chunk in prepared_chunks
                    ],
                )

                cursor.execute(
                    """
                    UPDATE docmind_documents.documents
                    SET chunk_count = %s,
                        embedding_model = %s,
                        embedding_dimensions = %s,
                        embedding_encoding = %s,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE document_id = %s
                      AND owner_user_id = %s;
                    """,
                    (
                        len(prepared_chunks),
                        embedding_model,
                        1536,
                        "float32-le",
                        document_id,
                        owner_user_id,
                    ),
                )

        return len(prepared_chunks)


    def delete_document_records(self, document_id, owner_user_id):
        """Delete database records for an owned document in deleting status.

        Blob deletion must succeed before this method is called.
        All database deletions occur in one transaction.
        """

        if not document_id:
            raise ValueError("document_id is required.")

        if not owner_user_id or not owner_user_id.strip():
            raise ValueError("owner_user_id is required.")

        document_query = """
            SELECT document_id, status
            FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
            FOR UPDATE;
        """

        conversation_query = """
            SELECT conversation_id
            FROM docmind_documents.conversations
            WHERE document_id = %s
              AND owner_user_id = %s
            FOR UPDATE;
        """

        delete_messages_query = """
            DELETE FROM docmind_documents.conversation_messages
            WHERE conversation_id = %s
              AND owner_user_id = %s;
        """

        delete_conversation_query = """
            DELETE FROM docmind_documents.conversations
            WHERE document_id = %s
              AND owner_user_id = %s;
        """

        delete_chunks_query = """
            DELETE FROM docmind_documents.document_chunks
            WHERE document_id = %s
              AND owner_user_id = %s;
        """

        delete_document_query = """
            DELETE FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
              AND status = 'deleting'
            RETURNING document_id;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    document_query,
                    (document_id, owner_user_id),
                )
                document = cursor.fetchone()

                if document is None:
                    return None

                if document["status"] != "deleting":
                    raise ValueError(
                        "Document must be in deleting status "
                        "before database records can be removed."
                    )

                cursor.execute(
                    conversation_query,
                    (document_id, owner_user_id),
                )
                conversation = cursor.fetchone()

                if conversation is not None:
                    cursor.execute(
                        delete_messages_query,
                        (
                            conversation["conversation_id"],
                            owner_user_id,
                        ),
                    )

                    cursor.execute(
                        delete_conversation_query,
                        (document_id, owner_user_id),
                    )

                cursor.execute(
                    delete_chunks_query,
                    (document_id, owner_user_id),
                )

                cursor.execute(
                    delete_document_query,
                    (document_id, owner_user_id),
                )

                return cursor.fetchone()

    def close(self):
        """Close the database connection pool."""

        if self.pool is not None:
            self.pool.close()
            self.pool = None
