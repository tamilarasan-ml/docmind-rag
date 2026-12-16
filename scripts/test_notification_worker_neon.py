
"""Safely test DOCMIND's notification worker against the isolated Neon test DB.

Supports:
- Local execution using .env.neon-test-pr08.
- GitHub Actions using environment variables populated from GitHub Secrets.
- Exact validation of the approved Neon test hostname, database and role.
- No real SMTP or email activity (mock notifier only).
- Verification of persisted notification job and attempt records.

Run locally from the project root:
    python .\\scripts\\test_notification_worker_neon.py
"""

import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import MagicMock

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

ENV_FILE = PROJECT_ROOT / ".env.neon-test-pr08"

EXPECTED_CONFIRMATION = "I_VERIFIED_THIS_IS_AN_ISOLATED_TEST_DATABASE"
EXPECTED_DATABASE = "docmind_test_app"
EXPECTED_HOST = (
    "ep-wild-base-bixnfq0p-pooler.c-5.ap-southeast-1.aws.neon.tech"
)
EXPECTED_ROLE = "docmind_pr08_test"

CURRENT_STAGE = "startup"


def stop(message):
    raise RuntimeError(message)


def verify_configuration():
    """Load and validate only the approved Neon test configuration."""
    global CURRENT_STAGE

    CURRENT_STAGE = "loading test configuration"

    # Local execution uses the dedicated test file.
    # GitHub Actions supplies the same variables through its environment.
    if ENV_FILE.is_file():
        load_dotenv(dotenv_path=ENV_FILE, override=True)

    CURRENT_STAGE = "checking confirmation marker"
    confirmation = os.getenv("DOCMIND_TEST_DATABASE_CONFIRM")
    if confirmation != EXPECTED_CONFIRMATION:
        stop("Test-database confirmation marker did not match.")

    CURRENT_STAGE = "checking configured database name"
    database_name = os.getenv("DOCMIND_TEST_DATABASE_NAME")
    if database_name != EXPECTED_DATABASE:
        stop("Configured test database name did not match.")

    CURRENT_STAGE = "checking configured database hostname"
    configured_host = os.getenv("DOCMIND_TEST_DATABASE_HOST")
    if configured_host != EXPECTED_HOST:
        stop("Configured test database hostname did not match.")

    CURRENT_STAGE = "checking database connection configuration"
    database_url = os.getenv("DOCMIND_TEST_DATABASE_URL")
    if not database_url:
        stop("Test database connection configuration is missing.")

    CURRENT_STAGE = "parsing database connection URL"
    parsed = urlparse(database_url)

    CURRENT_STAGE = "checking database URL scheme"
    if parsed.scheme not in ("postgres", "postgresql"):
        stop("The configured URL is not a PostgreSQL URL.")

    CURRENT_STAGE = "checking database URL hostname"
    if parsed.hostname != EXPECTED_HOST:
        stop("The URL hostname is not the approved Neon test host.")

    CURRENT_STAGE = "checking database URL database name"
    if parsed.path.lstrip("/") != EXPECTED_DATABASE:
        stop("The URL database name is not the approved test database.")

    CURRENT_STAGE = "checking database URL role"
    if parsed.username != EXPECTED_ROLE:
        stop("The URL role is not the approved restricted test role.")

    CURRENT_STAGE = "configuration validation complete"
    return database_url


def verify_database_identity(store):
    """Verify the actual connected database and restricted role."""
    with store.pool.connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT current_database() AS database_name, "
                "current_user AS database_role"
            )
            identity = cursor.fetchone()

    if identity["database_name"] != EXPECTED_DATABASE:
        stop("Connected database identity check failed.")

    if identity["database_role"] != EXPECTED_ROLE:
        stop("Connected database role check failed.")

    print("Database identity: VERIFIED")
    print("Database name: VERIFIED")
    print("Database role: VERIFIED")
    print("Neon test hostname: VERIFIED")


def main():
    global CURRENT_STAGE

    CURRENT_STAGE = "configuration validation"
    database_url = verify_configuration()
    print("Test database configuration: VERIFIED")

    # Configure the worker only after test database validation.
    os.environ["DOCMIND_ALERT_DATABASE_URL"] = database_url
    os.environ["DOCMIND_ALERT_WORKER_BATCH_SIZE"] = "1"

    CURRENT_STAGE = "worker module loading"

    from postgres_alert_store import PostgresAlertStore
    from notification_worker import run_worker

    CURRENT_STAGE = "database connection"

    setup_store = PostgresAlertStore(
        database_url,
        min_size=1,
        max_size=2,
        timeout=10,
        initialize_schema=False,
    )

    job_id = None

    try:
        CURRENT_STAGE = "database identity verification"
        verify_database_identity(setup_store)

        CURRENT_STAGE = "test notification job creation"

        created_at = time.time()

        job_id = setup_store.create_notification_job(
            event_type="pdf_processing_failure",
            notification_type="alert",
            alert_created_at=created_at,
            current_timestamp=created_at,
        )

        if job_id is None:
            stop("The test notification job could not be created.")

        print("Test notification job: CREATED")
        print(f"Test job ID: {job_id}")

    finally:
        setup_store.close()

    # Mock notifier guarantees that this test sends no real email.
    mock_notifier = MagicMock()

    CURRENT_STAGE = "notification worker execution"

    recorded_job_attempts = run_worker(
        database_url=database_url,
        notifier=mock_notifier,
        store_factory=PostgresAlertStore,
        job_id=job_id,
    )

    if recorded_job_attempts != 1:
        stop(
            "The worker did not record exactly one job attempt. "
            f"Recorded count: {recorded_job_attempts}"
        )

    CURRENT_STAGE = "notification delivery verification"

    mock_notifier.send_alert.assert_called_once()
    mock_notifier.send_recovery.assert_not_called()

    # Reconnect and verify persisted results.
    CURRENT_STAGE = "verification database connection"

    verify_store = PostgresAlertStore(
        database_url,
        min_size=1,
        max_size=2,
        timeout=10,
        initialize_schema=False,
    )

    try:
        CURRENT_STAGE = "persisted database identity verification"
        verify_database_identity(verify_store)

        CURRENT_STAGE = "persisted notification job verification"

        job = verify_store.get_notification_job(job_id)
        attempts = verify_store.get_notification_attempts(job_id)

        if not job:
            stop("The test notification job could not be retrieved.")

        if job["status"] != "sent":
            stop("The notification job status was not 'sent'.")

        if job["attempts"] != 1:
            stop("The notification job did not record exactly one attempt.")

        if job["claim_token"] is not None:
            stop("The notification job still has a claim token.")

        if job["lease_until"] is not None:
            stop("The notification job still has an active lease.")

        if job["sent_at"] is None:
            stop("The notification job has no sent_at timestamp.")

        if len(attempts) != 1:
            stop("Expected exactly one persisted notification attempt.")

        if attempts[0]["outcome"] != "sent":
            stop("The persisted notification outcome was not 'sent'.")

        if attempts[0]["error_code"] is not None:
            stop("The persisted notification attempt contains an error code.")

        print()
        print("WORKER INTEGRATION TEST: PASSED")
        print(f"Test job ID: {job_id}")
        print("Job status: sent")
        print("Recorded attempts: 1")
        print("Claim token cleared: YES")
        print("Lease cleared: YES")
        print("Attempt history persisted: YES")
        print("Mock notifier called once: YES")
        print("Mock recovery notifier not called: YES")
        print("Real email sent: NO")

    finally:
        verify_store.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("WORKER INTEGRATION TEST: FAILED")
        print(f"Failure stage: {CURRENT_STAGE}")
        print(f"Failure type: {type(exc).__name__}")
        print("Exception details hidden for security.")
        sys.exit(1)
