
import math
import sqlite3
import threading
import uuid


class AlertStore:
    """SQLite-backed event history, alert state and notification queue."""

    DEFAULT_MAX_ATTEMPTS = 3
    RETRY_DELAYS_SECONDS = (60, 300)

    def __init__(self, db_path):
        self.db_path = db_path
        self._lock = threading.RLock()

        self.connection = sqlite3.connect(
            db_path,
            check_same_thread=False,
            timeout=10,
        )
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA busy_timeout=10000")
        self.connection.execute("PRAGMA foreign_keys = ON")

        self._initialize_database()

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

    def _initialize_database(self):
        with self._lock:
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    timestamp REAL NOT NULL
                )
                """
            )

            self.connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_alert_events_type_timestamp
                ON alert_events (event_type, timestamp)
                """
            )

            # Persist streak-reset boundaries without deleting event history.
            # last_event_id distinguishes events recorded after a reset even
            # when they share the reset timestamp.
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_event_resets (
                    event_type TEXT PRIMARY KEY,
                    last_event_id INTEGER NOT NULL,
                    reset_at REAL NOT NULL
                )
                """
            )

            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    event_type TEXT PRIMARY KEY,
                    severity TEXT NOT NULL,
                    status TEXT NOT NULL
                        CHECK(status IN ('active', 'recovered')),
                    created_at REAL NOT NULL,
                    recovered_at REAL,
                    notification_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(notification_status IN (
                            'pending', 'sent', 'failed'
                        )),
                    notification_attempts INTEGER NOT NULL DEFAULT 0,
                    last_notification_attempt REAL
                )
                """
            )

            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS notification_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    notification_type TEXT NOT NULL
                        CHECK(notification_type IN ('alert', 'recovery')),
                    alert_created_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK(status IN ('pending', 'sent', 'failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    next_attempt_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    last_attempt_at REAL,
                    sent_at REAL,
                    last_error_code TEXT,
                    claim_token TEXT,
                    lease_until REAL,
                    UNIQUE (
                        event_type,
                        notification_type,
                        alert_created_at
                    )
                )
                """
            )

            # Migrate databases created before job claiming was introduced.
            columns = {
                row["name"]
                for row in self.connection.execute(
                    "PRAGMA table_info(notification_jobs)"
                ).fetchall()
            }

            if "claim_token" not in columns:
                self.connection.execute(
                    """
                    ALTER TABLE notification_jobs
                    ADD COLUMN claim_token TEXT
                    """
                )

            if "lease_until" not in columns:
                self.connection.execute(
                    """
                    ALTER TABLE notification_jobs
                    ADD COLUMN lease_until REAL
                    """
                )

            self.connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_notification_jobs_due
                ON notification_jobs (
                    status,
                    next_attempt_at,
                    lease_until
                )
                """
            )

            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS notification_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    attempted_at REAL NOT NULL,
                    outcome TEXT NOT NULL
                        CHECK(outcome IN ('sent', 'failed')),
                    error_code TEXT,
                    FOREIGN KEY(job_id)
                        REFERENCES notification_jobs(id)
                )
                """
            )

            self.connection.commit()

    # ---------------------------------------------------------
    # Event history
    # ---------------------------------------------------------

    def record_event(self, event_type, timestamp):
        """Persist one alert event."""
        self._validate_event_type(event_type)
        self._validate_timestamp(timestamp)

        with self._lock:
            self.connection.execute(
                """
                INSERT INTO alert_events (event_type, timestamp)
                VALUES (?, ?)
                """,
                (event_type, timestamp),
            )
            self.connection.commit()

    def get_events(self, event_type):
        """Return persisted timestamps in chronological order."""
        with self._lock:
            cursor = self.connection.execute(
                """
                SELECT timestamp
                FROM alert_events
                WHERE event_type = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (event_type,),
            )
            return [row[0] for row in cursor.fetchall()]

    def reset_event_streak(self, event_type, timestamp):
        """
        Persist a reset boundary for one event type.

        Historical events are retained. The last event ID makes the boundary
        unambiguous when events have identical timestamps.
        """
        self._validate_event_type(event_type)
        self._validate_timestamp(timestamp)

        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")

                row = self.connection.execute(
                    """
                    SELECT COALESCE(MAX(id), 0) AS last_event_id
                    FROM alert_events
                    WHERE event_type = ?
                    """,
                    (event_type,),
                ).fetchone()

                self.connection.execute(
                    """
                    INSERT INTO alert_event_resets (
                        event_type,
                        last_event_id,
                        reset_at
                    )
                    VALUES (?, ?, ?)
                    ON CONFLICT(event_type) DO UPDATE SET
                        last_event_id = excluded.last_event_id,
                        reset_at = excluded.reset_at
                    """,
                    (event_type, row["last_event_id"], timestamp),
                )
                self.connection.commit()
            except Exception:
                self.connection.rollback()
                raise

    def get_events_since_reset(self, event_type):
        """
        Return events recorded after the latest reset boundary.

        Results are ordered by insertion ID so callers can evaluate a true
        consecutive sequence. Events timestamped before the reset are
        excluded, including late-arriving out-of-order events.
        """
        self._validate_event_type(event_type)

        with self._lock:
            # Read the reset boundary and matching events in one SQL statement.
            # SQLite therefore evaluates both sides against one statement
            # snapshot, even when another connection resets this event type.
            cursor = self.connection.execute(
                """
                SELECT event.timestamp
                FROM alert_events AS event
                LEFT JOIN alert_event_resets AS reset
                    ON reset.event_type = event.event_type
                WHERE event.event_type = ?
                  AND (
                      reset.event_type IS NULL
                      OR (
                          event.id > reset.last_event_id
                          AND event.timestamp >= reset.reset_at
                      )
                  )
                ORDER BY event.id ASC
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

        with self._lock:
            self.connection.execute(
                """
                DELETE FROM alert_events
                WHERE event_type = ?
                  AND timestamp < ?
                """,
                (event_type, cutoff),
            )
            self.connection.commit()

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

        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")

                # Only prune events that are safely before the current
                # reset boundary. Never remove events in the active streak.
                event_rows = self.connection.execute(
                    """
                    SELECT event.id
                    FROM alert_events AS event
                    INNER JOIN alert_event_resets AS reset
                        ON reset.event_type = event.event_type
                    WHERE event.id <= reset.last_event_id
                      AND event.timestamp < ?
                    ORDER BY event.id ASC
                    LIMIT ?
                    """,
                    (event_cutoff, batch_size),
                ).fetchall()

                event_ids = [row["id"] for row in event_rows]

                events_deleted = 0

                if event_ids:
                    placeholders = ",".join("?" for _ in event_ids)
                    cursor = self.connection.execute(
                        f"""
                        DELETE FROM alert_events
                        WHERE id IN ({placeholders})
                        """,
                        event_ids,
                    )
                    events_deleted = cursor.rowcount

                # Select only old terminal jobs with no active claim/lease.
                job_rows = self.connection.execute(
                    """
                    SELECT id
                    FROM notification_jobs
                    WHERE (
                        (status = 'sent' AND sent_at < ?)
                        OR (
                            status = 'failed'
                            AND attempts >= max_attempts
                            AND last_attempt_at < ?
                        )
                    )
                      AND claim_token IS NULL
                      AND lease_until IS NULL
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (
                        notification_cutoff,
                        notification_cutoff,
                        batch_size,
                    ),
                ).fetchall()

                job_ids = [row["id"] for row in job_rows]

                attempts_deleted = 0
                jobs_deleted = 0

                if job_ids:
                    placeholders = ",".join("?" for _ in job_ids)

                    # Delete child attempt records before parent jobs.
                    cursor = self.connection.execute(
                        f"""
                        DELETE FROM notification_attempts
                        WHERE job_id IN ({placeholders})
                        """,
                        job_ids,
                    )
                    attempts_deleted = cursor.rowcount

                    cursor = self.connection.execute(
                        f"""
                        DELETE FROM notification_jobs
                        WHERE id IN ({placeholders})
                        """,
                        job_ids,
                    )
                    jobs_deleted = cursor.rowcount

                self.connection.commit()

                return {
                    "events_deleted": events_deleted,
                    "notification_jobs_deleted": jobs_deleted,
                    "notification_attempts_deleted": attempts_deleted,
                }

            except Exception:
                self.connection.rollback()
                raise

    # ---------------------------------------------------------
    # Alert state
    # ---------------------------------------------------------

    def activate_alert(self, event_type, severity, timestamp):
        """Create an active alert unless one is already active."""
        self._validate_event_type(event_type)

        if not isinstance(severity, str) or not severity.strip():
            raise ValueError("severity must be a non-empty string")

        self._validate_timestamp(timestamp)

        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")

                existing = self.connection.execute(
                    """
                    SELECT status
                    FROM alerts
                    WHERE event_type = ?
                    """,
                    (event_type,),
                ).fetchone()

                if existing and existing["status"] == "active":
                    self.connection.commit()
                    return False

                self.connection.execute(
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
                    VALUES (?, ?, 'active', ?, NULL, 'pending', 0, NULL)
                    ON CONFLICT(event_type) DO UPDATE SET
                        severity = excluded.severity,
                        status = 'active',
                        created_at = excluded.created_at,
                        recovered_at = NULL,
                        notification_status = 'pending',
                        notification_attempts = 0,
                        last_notification_attempt = NULL
                    """,
                    (event_type, severity, timestamp),
                )

                self.connection.commit()
                return True

            except Exception:
                self.connection.rollback()
                raise

    def get_alert(self, event_type):
        """Retrieve the persisted alert record."""
        with self._lock:
            row = self.connection.execute(
                """
                SELECT *
                FROM alerts
                WHERE event_type = ?
                """,
                (event_type,),
            ).fetchone()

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

        with self._lock:
            cursor = self.connection.execute(
                """
                UPDATE alerts
                SET notification_attempts = notification_attempts + 1,
                    last_notification_attempt = ?,
                    notification_status = ?
                WHERE event_type = ?
                  AND status = 'active'
                """,
                (timestamp, status, event_type),
            )
            self.connection.commit()
            return cursor.rowcount == 1

    def mark_recovered(self, event_type, timestamp):
        """Mark an active alert as recovered."""
        self._validate_timestamp(timestamp)

        with self._lock:
            cursor = self.connection.execute(
                """
                UPDATE alerts
                SET status = 'recovered',
                    recovered_at = ?
                WHERE event_type = ?
                  AND status = 'active'
                """,
                (timestamp, event_type),
            )
            self.connection.commit()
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

        with self._lock:
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO notification_jobs (
                    event_type,
                    notification_type,
                    alert_created_at,
                    status,
                    attempts,
                    max_attempts,
                    next_attempt_at,
                    created_at
                )
                VALUES (?, ?, ?, 'pending', 0, ?, ?, ?)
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
            self.connection.commit()

            if cursor.rowcount == 1:
                return cursor.lastrowid

            existing = self.connection.execute(
                """
                SELECT id
                FROM notification_jobs
                WHERE event_type = ?
                  AND notification_type = ?
                  AND alert_created_at = ?
                """,
                (event_type, notification_type, alert_created_at),
            ).fetchone()

            return existing["id"] if existing else None

    def get_notification_job(self, job_id):
        """Retrieve one notification job."""
        with self._lock:
            row = self.connection.execute(
                """
                SELECT *
                FROM notification_jobs
                WHERE id = ?
                """,
                (job_id,),
            ).fetchone()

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

        with self._lock:
            rows = self.connection.execute(
                """
                SELECT *
                FROM notification_jobs
                WHERE status = 'pending'
                  AND next_attempt_at <= ?
                ORDER BY next_attempt_at ASC, id ASC
                LIMIT ?
                """,
                (current_timestamp, limit),
            ).fetchall()

            return [dict(row) for row in rows]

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

        Jobs with expired leases can be reclaimed after a worker stops
        processing them. When job_id is supplied, only that job is eligible.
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

        claimed_jobs = []

        query = """
            SELECT id
            FROM notification_jobs
            WHERE status = 'pending'
            AND next_attempt_at <= ?
            AND (
                lease_until IS NULL
                OR lease_until <= ?
            )
        """

        params = [current_timestamp, current_timestamp]

        if job_id is not None:
            query += " AND id = ?"
            params.append(job_id)

        query += """
            ORDER BY next_attempt_at ASC, id ASC
            LIMIT ?
        """
        params.append(limit)

        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")

                rows = self.connection.execute(
                    query,
                    tuple(params),
                ).fetchall()

                for row in rows:
                    claimed_job_id = row["id"]
                    claim_token = uuid.uuid4().hex
                    lease_until = current_timestamp + lease_seconds

                    cursor = self.connection.execute(
                        """
                        UPDATE notification_jobs
                        SET claim_token = ?,
                            lease_until = ?
                        WHERE id = ?
                        AND status = 'pending'
                        AND (
                            lease_until IS NULL
                            OR lease_until <= ?
                        )
                        """,
                        (
                            claim_token,
                            lease_until,
                            claimed_job_id,
                            current_timestamp,
                        ),
                    )

                    if cursor.rowcount != 1:
                        continue

                    job = self.connection.execute(
                        """
                        SELECT *
                        FROM notification_jobs
                        WHERE id = ?
                        """,
                        (claimed_job_id,),
                    ).fetchone()

                    claimed_jobs.append(dict(job))

                self.connection.commit()
                return claimed_jobs

            except Exception:
                self.connection.rollback()
                raise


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

        with self._lock:
            try:
                self.connection.execute("BEGIN IMMEDIATE")

                job = self.connection.execute(
                    """
                    SELECT *
                    FROM notification_jobs
                    WHERE id = ?
                      AND status = 'pending'
                      AND claim_token = ?
                      AND lease_until > ?
                    """,
                    (job_id, claim_token, timestamp),
                ).fetchone()

                if not job:
                    self.connection.commit()
                    return False

                if timestamp < job["next_attempt_at"]:
                    self.connection.commit()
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

                cursor = self.connection.execute(
                    """
                    UPDATE notification_jobs
                    SET status = ?,
                        attempts = ?,
                        next_attempt_at = ?,
                        last_attempt_at = ?,
                        sent_at = ?,
                        last_error_code = ?,
                        claim_token = NULL,
                        lease_until = NULL
                    WHERE id = ?
                      AND status = 'pending'
                      AND claim_token = ?
                      AND lease_until > ?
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
                    self.connection.rollback()
                    return False

                outcome = "sent" if success else "failed"
                self.connection.execute(
                    """
                    INSERT INTO notification_attempts (
                        job_id,
                        attempt_number,
                        attempted_at,
                        outcome,
                        error_code
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        attempt_number,
                        timestamp,
                        outcome,
                        safe_error_code,
                    ),
                )

                self.connection.commit()
                return True

            except Exception:
                self.connection.rollback()
                raise

    def get_notification_attempts(self, job_id):
        """Return notification delivery history."""
        with self._lock:
            rows = self.connection.execute(
                """
                SELECT *
                FROM notification_attempts
                WHERE job_id = ?
                ORDER BY attempt_number ASC
                """,
                (job_id,),
            ).fetchall()

            return [dict(row) for row in rows]

    # ---------------------------------------------------------
    # Cleanup
    # ---------------------------------------------------------

    def close(self):
        """Close the SQLite connection."""
        with self._lock:
            self.connection.close()
