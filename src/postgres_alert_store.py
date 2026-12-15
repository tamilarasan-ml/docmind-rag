import math
import threading
import uuid

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class PostgresAlertStore:
    """PostgreSQL-backed event history, alert state and notification queue."""

    DEFAULT_MAX_ATTEMPTS = 3
    RETRY_DELAYS_SECONDS = (60, 300)

    def __init__(
        self,
        database_url,
        min_size=1,
        max_size=5,
        timeout=10,
        initialize_schema=False,
    ):
        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError("database_url must be a non-empty string")

        if (
            isinstance(min_size, bool)
            or not isinstance(min_size, int)
            or min_size < 1
        ):
            raise ValueError("min_size must be a positive integer")

        if (
            isinstance(max_size, bool)
            or not isinstance(max_size, int)
            or max_size < min_size
        ):
            raise ValueError("max_size must be an integer >= min_size")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be positive")

        if not isinstance(initialize_schema, bool):
            raise ValueError("initialize_schema must be a boolean")

        self._schema_lock = threading.Lock()
        self._schema_initialized = False

        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=min_size,
            max_size=max_size,
            timeout=timeout,
            kwargs={"row_factory": dict_row},
            open=True,
        )

        if initialize_schema:
            try:
                self.initialize_schema()
            except Exception:
                self.pool.close()
                raise

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    @staticmethod
    def _validate_timestamp(timestamp, name="timestamp"):
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
        ):
            raise ValueError(f"{name} must be a finite number")

    @staticmethod
    def _validate_event_type(event_type):
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")

    # ---------------------------------------------------------
    # Database initialization and migration
    # ---------------------------------------------------------

    def initialize_schema(self):
        """Create or migrate alert tables explicitly when authorised.

        Construction alone never performs DDL. Call this method only after
        verifying that the connected database is the intended environment.
        The operation is idempotent and safe to repeat.
        """
        with self._schema_lock:
            if self._schema_initialized:
                return
            self._create_or_migrate_schema()
            self._schema_initialized = True

    def _create_or_migrate_schema(self):
        statements = [
            """
            CREATE TABLE IF NOT EXISTS alert_events (
                id BIGSERIAL PRIMARY KEY,
                event_type TEXT NOT NULL,
                timestamp DOUBLE PRECISION NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS
            idx_alert_events_type_timestamp
            ON alert_events (event_type, timestamp)
            """,
            """
            CREATE TABLE IF NOT EXISTS alert_event_resets (
                event_type TEXT PRIMARY KEY,
                last_event_id BIGINT NOT NULL,
                reset_at DOUBLE PRECISION NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS alerts (
                event_type TEXT PRIMARY KEY,
                severity TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN ('active', 'recovered')),
                created_at DOUBLE PRECISION NOT NULL,
                recovered_at DOUBLE PRECISION,
                notification_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(notification_status IN (
                        'pending', 'sent', 'failed'
                    )),
                notification_attempts INTEGER NOT NULL DEFAULT 0,
                last_notification_attempt DOUBLE PRECISION
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS notification_jobs (
                id BIGSERIAL PRIMARY KEY,
                event_type TEXT NOT NULL,
                notification_type TEXT NOT NULL
                    CHECK(notification_type IN ('alert', 'recovery')),
                alert_created_at DOUBLE PRECISION NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'sent', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                next_attempt_at DOUBLE PRECISION NOT NULL,
                created_at DOUBLE PRECISION NOT NULL,
                last_attempt_at DOUBLE PRECISION,
                sent_at DOUBLE PRECISION,
                last_error_code TEXT,
                claim_token TEXT,
                lease_until DOUBLE PRECISION,
                UNIQUE (
                    event_type,
                    notification_type,
                    alert_created_at
                )
            )
            """,
            """
            ALTER TABLE notification_jobs
            ADD COLUMN IF NOT EXISTS claim_token TEXT
            """,
            """
            ALTER TABLE notification_jobs
            ADD COLUMN IF NOT EXISTS lease_until DOUBLE PRECISION
            """,
            """
            CREATE INDEX IF NOT EXISTS
            idx_notification_jobs_due
            ON notification_jobs (
                status,
                next_attempt_at,
                lease_until
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS notification_attempts (
                id BIGSERIAL PRIMARY KEY,
                job_id BIGINT NOT NULL
                    REFERENCES notification_jobs(id),
                attempt_number INTEGER NOT NULL,
                attempted_at DOUBLE PRECISION NOT NULL,
                outcome TEXT NOT NULL
                    CHECK(outcome IN ('sent', 'failed')),
                error_code TEXT
            )
            """,
        ]

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                for statement in statements:
                    cursor.execute(statement)

    # ---------------------------------------------------------
    # Event history
    # ---------------------------------------------------------

    def record_event(self, event_type, timestamp):
        """Persist one alert event."""
        self._validate_event_type(event_type)
        self._validate_timestamp(timestamp)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                # Serialize event insertion with streak resets for this event
                # type so a concurrent event cannot fall on the wrong side
                # of a reset boundary.
                cursor.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    )
                    """,
                    (event_type,),
                )
                cursor.execute(
                    """
                    INSERT INTO alert_events (event_type, timestamp)
                    VALUES (%s, %s)
                    """,
                    (event_type, timestamp),
                )

    def reset_event_streak(self, event_type, timestamp):
        """Persist a reset boundary without deleting historical events."""
        self._validate_event_type(event_type)
        self._validate_timestamp(timestamp)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                # Use the same per-event lock as record_event. The event ID
                # boundary also handles events sharing the reset timestamp.
                cursor.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    )
                    """,
                    (event_type,),
                )
                cursor.execute(
                    """
                    SELECT COALESCE(MAX(id), 0) AS last_event_id
                    FROM alert_events
                    WHERE event_type = %s
                    """,
                    (event_type,),
                )
                row = cursor.fetchone()
                last_event_id = row["last_event_id"]

                cursor.execute(
                    """
                    INSERT INTO alert_event_resets (
                        event_type,
                        last_event_id,
                        reset_at
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (event_type) DO UPDATE SET
                        last_event_id = EXCLUDED.last_event_id,
                        reset_at = EXCLUDED.reset_at
                    """,
                    (event_type, last_event_id, timestamp),
                )

    def get_events_since_reset(self, event_type):
        """Return events after the persisted reset boundary, in event order."""
        self._validate_event_type(event_type)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT events.timestamp
                    FROM alert_events AS events
                    LEFT JOIN alert_event_resets AS resets
                      ON resets.event_type = events.event_type
                    WHERE events.event_type = %s
                      AND (
                          resets.event_type IS NULL
                          OR (
                              events.id > resets.last_event_id
                              AND events.timestamp >= resets.reset_at
                          )
                      )
                    ORDER BY events.id ASC
                    """,
                    (event_type,),
                )
                return [row["timestamp"] for row in cursor.fetchall()]

    def get_events(self, event_type):
        """Return persisted timestamps in chronological order."""
        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT timestamp
                    FROM alert_events
                    WHERE event_type = %s
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (event_type,),
                )
                return [row["timestamp"] for row in cursor.fetchall()]

    def prune_events(self, event_type, current_timestamp, window_seconds):
        """Delete events older than the specified sliding time window."""
        self._validate_timestamp(current_timestamp, "current_timestamp")

        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, (int, float))
            or not math.isfinite(window_seconds)
            or window_seconds < 0
        ):
            raise ValueError(
                "window_seconds must be a non-negative number"
            )

        cutoff = current_timestamp - window_seconds

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    DELETE FROM alert_events
                    WHERE event_type = %s
                      AND timestamp < %s
                    """,
                    (event_type, cutoff),
                )

    def cleanup_retention(
        self,
        current_timestamp,
        event_retention_seconds,
        notification_retention_seconds,
        batch_size=500,
    ):
        """Delete safely expired event history and terminal notification jobs."""
        self._validate_timestamp(current_timestamp, "current_timestamp")

        for value, name in (
            (event_retention_seconds, "event_retention_seconds"),
            (notification_retention_seconds, "notification_retention_seconds"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative number")

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        event_cutoff = current_timestamp - event_retention_seconds
        notification_cutoff = (
            current_timestamp - notification_retention_seconds
        )

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                # Delete only events safely before the current reset boundary.
                cursor.execute(
                    """
                    SELECT event.id
                    FROM alert_events AS event
                    INNER JOIN alert_event_resets AS reset
                        ON reset.event_type = event.event_type
                    WHERE event.id <= reset.last_event_id
                      AND event.timestamp < %s
                    ORDER BY event.id ASC
                    LIMIT %s
                    FOR UPDATE OF event SKIP LOCKED
                    """,
                    (event_cutoff, batch_size),
                )
                event_ids = [row["id"] for row in cursor.fetchall()]

                events_deleted = 0

                if event_ids:
                    cursor.execute(
                        """
                        DELETE FROM alert_events
                        WHERE id = ANY(%s)
                        """,
                        (event_ids,),
                    )
                    events_deleted = cursor.rowcount

                # Select only expired terminal jobs without active leases.
                cursor.execute(
                    """
                    SELECT id
                    FROM notification_jobs
                    WHERE (
                        (status = 'sent' AND sent_at < %s)
                        OR (
                            status = 'failed'
                            AND attempts >= max_attempts
                            AND last_attempt_at < %s
                        )
                    )
                      AND claim_token IS NULL
                      AND lease_until IS NULL
                    ORDER BY id ASC
                    LIMIT %s
                    FOR UPDATE SKIP LOCKED
                    """,
                    (
                        notification_cutoff,
                        notification_cutoff,
                        batch_size,
                    ),
                )
                job_ids = [row["id"] for row in cursor.fetchall()]

                attempts_deleted = 0
                jobs_deleted = 0

                if job_ids:
                    cursor.execute(
                        """
                        DELETE FROM notification_attempts
                        WHERE job_id = ANY(%s)
                        """,
                        (job_ids,),
                    )
                    attempts_deleted = cursor.rowcount

                    cursor.execute(
                        """
                        DELETE FROM notification_jobs
                        WHERE id = ANY(%s)
                        """,
                        (job_ids,),
                    )
                    jobs_deleted = cursor.rowcount

                return {
                    "events_deleted": events_deleted,
                    "notification_jobs_deleted": jobs_deleted,
                    "notification_attempts_deleted": attempts_deleted,
                }

    # ---------------------------------------------------------
    # Alert state
    # ---------------------------------------------------------

    def activate_alert(self, event_type, severity, timestamp):
        """
        Create an active alert unless one is already active.

        The transaction-scoped advisory lock serializes activation attempts
        for the same event_type, including when no alerts row exists yet.
        """
        self._validate_event_type(event_type)

        if not isinstance(severity, str) or not severity.strip():
            raise ValueError("severity must be a non-empty string")

        self._validate_timestamp(timestamp)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                # A row lock cannot protect a row that does not exist.
                # This transaction-scoped lock protects that first insert.
                cursor.execute(
                    """
                    SELECT pg_advisory_xact_lock(
                        hashtextextended(%s, 0)
                    )
                    """,
                    (event_type,),
                )

                cursor.execute(
                    """
                    SELECT status
                    FROM alerts
                    WHERE event_type = %s
                    FOR UPDATE
                    """,
                    (event_type,),
                )
                existing = cursor.fetchone()

                if existing and existing["status"] == "active":
                    return False

                cursor.execute(
                    """
                    INSERT INTO alerts (
                        event_type,
                        severity,
                        status,
                        created_at,
                        recovered_at,
                        notification_status,
                        notification_attempts,
                        last_notification_attempt
                    )
                    VALUES (%s, %s, 'active', %s, NULL, 'pending', 0, NULL)
                    ON CONFLICT(event_type) DO UPDATE SET
                        severity = EXCLUDED.severity,
                        status = 'active',
                        created_at = EXCLUDED.created_at,
                        recovered_at = NULL,
                        notification_status = 'pending',
                        notification_attempts = 0,
                        last_notification_attempt = NULL
                    """,
                    (event_type, severity, timestamp),
                )

                return True

    def get_alert(self, event_type):
        """Retrieve the persisted alert record."""
        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT *
                    FROM alerts
                    WHERE event_type = %s
                    """,
                    (event_type,),
                )
                row = cursor.fetchone()
                return dict(row) if row else None

    def record_notification_attempt(
        self,
        event_type,
        timestamp,
        status,
    ):
        """Maintain the original alert-level notification tracking API."""
        self._validate_timestamp(timestamp)

        if status not in ("pending", "sent", "failed"):
            raise ValueError("Invalid notification status")

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE alerts
                    SET notification_attempts = notification_attempts + 1,
                        last_notification_attempt = %s,
                        notification_status = %s
                    WHERE event_type = %s
                      AND status = 'active'
                    """,
                    (timestamp, status, event_type),
                )
                return cursor.rowcount == 1

    def mark_recovered(self, event_type, timestamp):
        """Mark an active alert as recovered."""
        self._validate_timestamp(timestamp)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE alerts
                    SET status = 'recovered',
                        recovered_at = %s
                    WHERE event_type = %s
                      AND status = 'active'
                    """,
                    (timestamp, event_type),
                )
                return cursor.rowcount == 1

    # ---------------------------------------------------------
    # Notification job creation and retrieval
    # ---------------------------------------------------------

    def create_notification_job(
        self,
        event_type,
        notification_type,
        alert_created_at,
        current_timestamp,
        max_attempts=DEFAULT_MAX_ATTEMPTS,
    ):
        """Create an independent alert or recovery notification job."""
        self._validate_event_type(event_type)
        self._validate_timestamp(alert_created_at, "alert_created_at")
        self._validate_timestamp(current_timestamp, "current_timestamp")

        if notification_type not in ("alert", "recovery"):
            raise ValueError("Invalid notification_type")

        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO notification_jobs (
                        event_type,
                        notification_type,
                        alert_created_at,
                        status,
                        attempts,
                        max_attempts,
                        next_attempt_at,
                        created_at
                    )
                    VALUES (%s, %s, %s, 'pending', 0, %s, %s, %s)
                    ON CONFLICT (
                        event_type,
                        notification_type,
                        alert_created_at
                    )
                    DO NOTHING
                    RETURNING id
                    """,
                    (
                        event_type,
                        notification_type,
                        alert_created_at,
                        max_attempts,
                        current_timestamp,
                        current_timestamp,
                    ),
                )
                row = cursor.fetchone()

                if row:
                    return row["id"]

                cursor.execute(
                    """
                    SELECT id
                    FROM notification_jobs
                    WHERE event_type = %s
                      AND notification_type = %s
                      AND alert_created_at = %s
                    """,
                    (event_type, notification_type, alert_created_at),
                )
                existing = cursor.fetchone()
                return existing["id"] if existing else None

    def get_notification_job(self, job_id):
        """Retrieve one notification job."""
        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT *
                    FROM notification_jobs
                    WHERE id = %s
                    """,
                    (job_id,),
                )
                row = cursor.fetchone()
                return dict(row) if row else None

    def get_due_notification_jobs(self, current_timestamp, limit=50):
        """Return due pending jobs, including unclaimed jobs."""
        self._validate_timestamp(current_timestamp, "current_timestamp")

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT *
                    FROM notification_jobs
                    WHERE status = 'pending'
                      AND next_attempt_at <= %s
                    ORDER BY next_attempt_at ASC, id ASC
                    LIMIT %s
                    """,
                    (current_timestamp, limit),
                )
                return [dict(row) for row in cursor.fetchall()]

    # ---------------------------------------------------------
    # Atomic notification job claiming
    # ---------------------------------------------------------

    def claim_notification_jobs(
        self,
        current_timestamp,
        limit=50,
        lease_seconds=120,
        job_id=None,
    ):
        """
        Atomically claim due jobs for one worker.

        When job_id is supplied, only that job is eligible.
        Otherwise, normal batch processing is preserved.
        """
        self._validate_timestamp(
            current_timestamp,
            "current_timestamp",
        )

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("lease_seconds must be positive")

        lease_until = current_timestamp + lease_seconds

        query = """
            SELECT *
            FROM notification_jobs
            WHERE status = 'pending'
            AND next_attempt_at <= %s
            AND (
                lease_until IS NULL
                OR lease_until <= %s
            )
        """

        params = [current_timestamp, current_timestamp]

        if job_id is not None:
            query += " AND id = %s"
            params.append(job_id)

        query += """
            ORDER BY next_attempt_at ASC, id ASC
            LIMIT %s
            FOR UPDATE SKIP LOCKED
        """
        params.append(limit)

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, tuple(params))
                selected_jobs = cursor.fetchall()
                claimed_jobs = []

                for job in selected_jobs:
                    claim_token = uuid.uuid4().hex

                    cursor.execute(
                        """
                        UPDATE notification_jobs
                        SET claim_token = %s,
                            lease_until = %s
                        WHERE id = %s
                        AND status = 'pending'
                        RETURNING *
                        """,
                        (claim_token, lease_until, job["id"]),
                    )

                    claimed = cursor.fetchone()

                    if claimed:
                        claimed_jobs.append(dict(claimed))

                return claimed_jobs


    # ---------------------------------------------------------
    # Notification attempt tracking
    # ---------------------------------------------------------

    def record_job_attempt(
        self,
        job_id,
        timestamp,
        success,
        claim_token,
        error_code=None,
    ):
        """Record a delivery attempt only for the current unexpired claim."""
        self._validate_timestamp(timestamp)

        if not isinstance(success, bool):
            raise ValueError("success must be a boolean")

        if not isinstance(claim_token, str) or not claim_token.strip():
            raise ValueError("claim_token must be a non-empty string")

        if error_code is not None and not isinstance(error_code, str):
            raise ValueError("error_code must be a string or None")

        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT *
                    FROM notification_jobs
                    WHERE id = %s
                      AND status = 'pending'
                      AND claim_token = %s
                      AND lease_until > %s
                    FOR UPDATE
                    """,
                    (job_id, claim_token, timestamp),
                )
                job = cursor.fetchone()

                if not job:
                    return False

                if timestamp < job["next_attempt_at"]:
                    return False

                attempt_number = job["attempts"] + 1

                if success:
                    status = "sent"
                    next_attempt_at = timestamp
                    sent_at = timestamp
                    safe_error_code = None
                elif attempt_number >= job["max_attempts"]:
                    status = "failed"
                    next_attempt_at = timestamp
                    sent_at = None
                    safe_error_code = error_code
                else:
                    status = "pending"
                    retry_index = min(
                        attempt_number - 1,
                        len(self.RETRY_DELAYS_SECONDS) - 1,
                    )
                    delay = self.RETRY_DELAYS_SECONDS[retry_index]
                    next_attempt_at = timestamp + delay
                    sent_at = None
                    safe_error_code = error_code

                cursor.execute(
                    """
                    UPDATE notification_jobs
                    SET status = %s,
                        attempts = %s,
                        next_attempt_at = %s,
                        last_attempt_at = %s,
                        sent_at = %s,
                        last_error_code = %s,
                        claim_token = NULL,
                        lease_until = NULL
                    WHERE id = %s
                      AND status = 'pending'
                      AND claim_token = %s
                      AND lease_until > %s
                    """,
                    (
                        status,
                        attempt_number,
                        next_attempt_at,
                        timestamp,
                        sent_at,
                        safe_error_code,
                        job_id,
                        claim_token,
                        timestamp,
                    ),
                )

                if cursor.rowcount != 1:
                    return False

                outcome = "sent" if success else "failed"

                cursor.execute(
                    """
                    INSERT INTO notification_attempts (
                        job_id,
                        attempt_number,
                        attempted_at,
                        outcome,
                        error_code
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        job_id,
                        attempt_number,
                        timestamp,
                        outcome,
                        safe_error_code,
                    ),
                )

                return True

    def get_notification_attempts(self, job_id):
        """Return notification delivery history."""
        with self.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT *
                    FROM notification_attempts
                    WHERE job_id = %s
                    ORDER BY attempt_number ASC
                    """,
                    (job_id,),
                )
                return [dict(row) for row in cursor.fetchall()]

    # ---------------------------------------------------------
    # Cleanup
    # ---------------------------------------------------------

    def close(self):
        """Close the PostgreSQL connection pool."""
        self.pool.close()
