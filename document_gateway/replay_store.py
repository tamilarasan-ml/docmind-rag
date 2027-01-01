
import os

import psycopg


class ReplayStoreConfigurationError(RuntimeError):
    """Raised when replay protection is not configured."""


def consume_assertion(jti: str, user_id: str, expires_at: int) -> bool:
    """
    Atomically register an assertion identifier.

    Returns True only for the first use. Repeated identifiers are rejected.
    """

    database_url = os.environ.get("DOCMIND_DOCUMENT_DATABASE_URL")

    if not database_url:
        raise ReplayStoreConfigurationError(
            "Document database connection is not configured."
        )

    with psycopg.connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                DELETE FROM docmind_documents.identity_assertion_replays
                WHERE expires_at <= NOW()
                """
            )

            cursor.execute(
                """
                INSERT INTO docmind_documents.identity_assertion_replays
                    (jti, user_id, expires_at)
                VALUES
                    (%s, %s, TO_TIMESTAMP(%s))
                ON CONFLICT (jti) DO NOTHING
                RETURNING jti
                """,
                (jti, user_id, expires_at),
            )

            return cursor.fetchone() is not None
