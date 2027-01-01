
"""PostgreSQL persistence for DOCMIND document conversations."""

import os
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool


class PostgresConversationStore:
    """Manages owner-scoped document conversations and chat history."""

    DEFAULT_MIN_POOL_SIZE = 1
    DEFAULT_MAX_POOL_SIZE = 5
    DEFAULT_TIMEOUT = 10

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

    def get_or_create_conversation(
        self,
        document_id,
        owner_user_id,
    ):
        """Return the owner's existing conversation or create one.

        Conversations are available only for documents with ready status.
        """

        if not document_id:
            raise ValueError("document_id is required.")

        if (
            not isinstance(owner_user_id, str)
            or not owner_user_id.strip()
        ):
            raise ValueError("owner_user_id is required.")

        document_query = """
            SELECT document_id
            FROM docmind_documents.documents
            WHERE document_id = %s
              AND owner_user_id = %s
              AND status = 'ready'
            FOR UPDATE;
        """

        insert_query = """
            INSERT INTO docmind_documents.conversations (
                conversation_id,
                document_id,
                owner_user_id
            )
            VALUES (%s, %s, %s)
            ON CONFLICT (document_id) DO NOTHING;
        """

        conversation_query = """
            SELECT
                conversation_id,
                document_id,
                owner_user_id,
                created_at,
                updated_at
            FROM docmind_documents.conversations
            WHERE document_id = %s
              AND owner_user_id = %s
            LIMIT 1;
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

                cursor.execute(
                    insert_query,
                    (str(uuid4()), document_id, owner_user_id),
                )

                cursor.execute(
                    conversation_query,
                    (document_id, owner_user_id),
                )

                return cursor.fetchone()

    def add_message(
        self,
        conversation_id,
        owner_user_id,
        role,
        content,
        citations=None,
    ):
        """Persist a message for an owner-verified, ready document."""

        if not conversation_id:
            raise ValueError("conversation_id is required.")

        if (
            not isinstance(owner_user_id, str)
            or not owner_user_id.strip()
        ):
            raise ValueError("owner_user_id is required.")

        if role not in ("user", "assistant"):
            raise ValueError(
                "role must be either 'user' or 'assistant'."
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError("content is required.")

        if citations is None:
            citations = []

        if not isinstance(citations, list):
            raise ValueError("citations must be a list.")

        verify_query = """
            SELECT c.conversation_id
            FROM docmind_documents.conversations AS c
            INNER JOIN docmind_documents.documents AS d
                ON d.document_id = c.document_id
               AND d.owner_user_id = c.owner_user_id
            WHERE c.conversation_id = %s
              AND c.owner_user_id = %s
              AND d.status = 'ready'
            FOR UPDATE OF c, d;
        """

        insert_query = """
            INSERT INTO docmind_documents.conversation_messages (
                message_id,
                conversation_id,
                owner_user_id,
                role,
                content,
                citations
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING
                message_id,
                conversation_id,
                owner_user_id,
                role,
                content,
                citations,
                created_at;
        """

        update_query = """
            UPDATE docmind_documents.conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = %s
              AND owner_user_id = %s;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    verify_query,
                    (conversation_id, owner_user_id),
                )

                if cursor.fetchone() is None:
                    return None

                cursor.execute(
                    insert_query,
                    (
                        str(uuid4()),
                        conversation_id,
                        owner_user_id,
                        role,
                        content,
                        Jsonb(citations),
                    ),
                )

                message = cursor.fetchone()

                cursor.execute(
                    update_query,
                    (conversation_id, owner_user_id),
                )

                return message

    def get_messages(
        self,
        conversation_id,
        owner_user_id,
    ):
        """Retrieve ready-document conversation history chronologically."""

        if not conversation_id:
            raise ValueError("conversation_id is required.")

        if (
            not isinstance(owner_user_id, str)
            or not owner_user_id.strip()
        ):
            raise ValueError("owner_user_id is required.")

        query = """
            SELECT
                m.message_id,
                m.conversation_id,
                m.owner_user_id,
                m.role,
                m.content,
                m.citations,
                m.created_at
            FROM docmind_documents.conversation_messages AS m
            INNER JOIN docmind_documents.conversations AS c
                ON c.conversation_id = m.conversation_id
               AND c.owner_user_id = m.owner_user_id
            INNER JOIN docmind_documents.documents AS d
                ON d.document_id = c.document_id
               AND d.owner_user_id = c.owner_user_id
            WHERE m.conversation_id = %s
              AND m.owner_user_id = %s
              AND d.status = 'ready'
            ORDER BY m.created_at ASC, m.message_id ASC;
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    query,
                    (conversation_id, owner_user_id),
                )
                return cursor.fetchall()

    def close(self):
        """Close the database connection pool."""

        if self.pool is not None:
            self.pool.close()
            self.pool = None
