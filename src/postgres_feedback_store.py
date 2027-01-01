
"""PostgreSQL persistence for DOCMIND user feedback."""

import os
import math

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from feedback_store import FEEDBACK_STATUSES


class PostgresFeedbackStore:
    """PostgreSQL-backed feedback storage.

    Uses a dedicated feedback database connection.
    Construction never creates or modifies database schemas.
    """

    TABLE_NAME = "docmind_feedback.feedback_submissions"

    def __init__(
        self,
        database_url=None,
        min_size=1,
        max_size=5,
        timeout=10,
    ):
        if database_url is None:
            database_url = os.getenv("DOCMIND_FEEDBACK_DATABASE_URL")

            if database_url is None:
                raise RuntimeError(
                    "Feedback database configuration is unavailable."
                )

        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError("database_url must be a non-empty string")

        if (
            isinstance(min_size, bool)
            or not isinstance(min_size, int)
            or min_size < 1
        ):
            raise ValueError("min_size must be a positive integer.")

        if (
            isinstance(max_size, bool)
            or not isinstance(max_size, int)
            or max_size < min_size
        ):
            raise ValueError("max_size must be an integer >= min_size.")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number.")

        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            kwargs={"row_factory": dict_row},
            open=True,
        )

    def submit_feedback(self, feedback):
        """Persist one validated feedback submission."""

        required_fields = {
            "user_id",
            "provider",
            "category",
            "rating",
            "comments",
        }

        if not isinstance(feedback, dict) or not required_fields.issubset(
            feedback
        ):
            raise ValueError("Invalid feedback submission.")

        query = f"""
            INSERT INTO {self.TABLE_NAME}
                (user_id, provider, category, rating, comments)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING
                feedback_id,
                user_id,
                provider,
                category,
                rating,
                comments,
                status,
                created_at,
                updated_at
        """

        parameters = (
            feedback["user_id"],
            feedback["provider"],
            feedback["category"],
            feedback["rating"],
            feedback["comments"],
        )

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, parameters)
                return cursor.fetchone()

    def list_feedback(self, *, status=None, limit=100, offset=0):
        """Retrieve feedback for an authorized owner.

        Owner authorization must be enforced by the calling service
        before this method is invoked.
        """

        if status is not None and status not in FEEDBACK_STATUSES:
            raise ValueError("Unsupported feedback status.")

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 500
        ):
            raise ValueError("limit must be between 1 and 500.")

        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or offset < 0
        ):
            raise ValueError("offset must be a non-negative integer.")

        query = f"""
            SELECT
                feedback_id,
                user_id,
                provider,
                category,
                rating,
                comments,
                status,
                created_at,
                updated_at
            FROM {self.TABLE_NAME}
        """

        parameters = []

        if status is not None:
            query += " WHERE status = %s"
            parameters.append(status)

        query += " ORDER BY created_at DESC LIMIT %s OFFSET %s"
        parameters.extend((limit, offset))

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, tuple(parameters))
                return cursor.fetchall()

    def update_feedback_status(self, feedback_id, status):
        """Update the review status of a feedback submission."""

        if status not in FEEDBACK_STATUSES:
            raise ValueError("Unsupported feedback status.")

        query = f"""
            UPDATE {self.TABLE_NAME}
            SET status = %s, updated_at = CURRENT_TIMESTAMP
            WHERE feedback_id = %s
            RETURNING
                feedback_id,
                user_id,
                provider,
                category,
                rating,
                comments,
                status,
                created_at,
                updated_at
        """

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (status, feedback_id))
                return cursor.fetchone()


    def close(self):
        """Release the PostgreSQL connection pool."""

        self.pool.close()
