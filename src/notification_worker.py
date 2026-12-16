
"""DOCMIND PR-08 one-shot notification worker.

Processes due notification jobs from PostgreSQL and sends them through SMTP.

This worker deliberately does not create or migrate database tables.
The required schema must already exist in the target database.
"""

import logging
import os
import sys
import time

from alert_notifier import SMTPAlertNotifier
from alert_rules import get_alert_rules
from alerting import AlertManager
from postgres_alert_store import PostgresAlertStore


logger = logging.getLogger("docmind.notification_worker")

DEFAULT_BATCH_SIZE = 50
DEFAULT_POOL_SIZE = 5
DATABASE_TIMEOUT_SECONDS = 10


def configure_logging():
    """Configure safe application logging."""
    requested_level = os.getenv("DOCMIND_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, requested_level, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def get_database_url():
    """Read the explicitly configured notification database URL."""
    database_url = os.getenv("DOCMIND_ALERT_DATABASE_URL")

    if not isinstance(database_url, str) or not database_url.strip():
        raise RuntimeError(
            "DOCMIND_ALERT_DATABASE_URL is not configured"
        )

    return database_url.strip()


def get_batch_size():
    """Read and validate the maximum number of jobs per worker run."""
    raw_value = os.getenv(
        "DOCMIND_ALERT_WORKER_BATCH_SIZE",
        str(DEFAULT_BATCH_SIZE),
    )

    try:
        batch_size = int(raw_value)
    except (TypeError, ValueError):
        raise ValueError(
            "DOCMIND_ALERT_WORKER_BATCH_SIZE must be a positive integer"
        ) from None

    if batch_size < 1:
        raise ValueError(
            "DOCMIND_ALERT_WORKER_BATCH_SIZE must be a positive integer"
        )

    return batch_size



def run_worker(
    database_url=None,
    notifier=None,
    store_factory=PostgresAlertStore,
    clock=None,
    job_id=None,
):
    """Run one notification-processing cycle.

    Dependencies can be injected for isolated unit testing.
    No schema creation or migration is performed here.
    """
    database_url = database_url or get_database_url()
    batch_size = get_batch_size()

    if notifier is None:
        notifier = SMTPAlertNotifier()

    store = None

    try:
        store = store_factory(
            database_url,
            min_size=1,
            max_size=DEFAULT_POOL_SIZE,
            timeout=DATABASE_TIMEOUT_SECONDS,
        )

        # Verify database connectivity before processing jobs.
        with store.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()

        manager = AlertManager(
            notifier=notifier,
            rules=get_alert_rules(),
            store=store,
            clock=clock,
        )

        current_timestamp = time.time()

        recorded_job_attempts = manager.process_pending_notifications(
            timestamp=current_timestamp,
            limit=batch_size,
            job_id=job_id,
        )

        logger.info(
            "Notification worker run completed; "
            "recorded_job_attempts=%d",
            recorded_job_attempts,
        )

        return recorded_job_attempts

    finally:
        if store is not None:
            store.close()
            logger.info("Notification worker database pool closed")



def main():
    """Application entry point for scheduled or manual execution."""
    configure_logging()

    try:
        run_worker()
        return 0

    except Exception as exc:
        # Do not log connection URLs, SMTP credentials or raw exception text.
        logger.error(
            "Notification worker failed; error_type=%s",
            type(exc).__name__,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
