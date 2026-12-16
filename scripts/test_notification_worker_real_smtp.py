
"""Test the actual DOCMIND notification worker with real SMTP.

Uses only the explicitly approved isolated Neon test database.
Creates one uniquely identified alert job and processes only that job.
Sends one real test email through the configured DOCMIND SMTP account.
Does not initialize or migrate the database schema.
"""

import os
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse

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


def stop(message):
    raise RuntimeError(message)


def verify_configuration():
    if ENV_FILE.is_file():
        load_dotenv(dotenv_path=ENV_FILE, override=True)

    if os.getenv("DOCMIND_TEST_DATABASE_CONFIRM") != EXPECTED_CONFIRMATION:
        stop("Test-database confirmation marker did not match.")

    if os.getenv("DOCMIND_TEST_DATABASE_NAME") != EXPECTED_DATABASE:
        stop("Configured test database name did not match.")

    if os.getenv("DOCMIND_TEST_DATABASE_HOST") != EXPECTED_HOST:
        stop("Configured test database hostname did not match.")

    database_url = os.getenv("DOCMIND_TEST_DATABASE_URL")
    if not database_url:
        stop("Test database connection configuration is missing.")

    parsed = urlparse(database_url)

    if parsed.scheme not in ("postgres", "postgresql"):
        stop("The configured URL is not a PostgreSQL URL.")

    if parsed.hostname != EXPECTED_HOST:
        stop("The URL hostname is not the approved Neon test host.")

    if parsed.path.lstrip("/") != EXPECTED_DATABASE:
        stop("The URL database name is not the approved test database.")

    if parsed.username != EXPECTED_ROLE:
        stop("The URL role is not the approved restricted test role.")

    required_smtp_variables = (
        "DOCMIND_ALERT_EMAIL",
        "DOCMIND_ALERT_EMAIL_PASSWORD",
        "DOCMIND_ALERT_RECIPIENT",
    )

    for variable in required_smtp_variables:
        if not os.getenv(variable):
            stop(f"Required SMTP configuration is missing: {variable}")

    return database_url


def verify_database_identity(store):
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

    print("Connected Neon test database identity: VERIFIED")


def main():
    database_url = verify_configuration()

    os.environ["DOCMIND_ALERT_DATABASE_URL"] = database_url
    os.environ["DOCMIND_ALERT_WORKER_BATCH_SIZE"] = "1"

    from postgres_alert_store import PostgresAlertStore
    from notification_worker import run_worker
    from alert_notifier import SMTPAlertNotifier

    # Validate the real SMTP configuration before creating a database job.
    notifier = SMTPAlertNotifier()
    setup_store = PostgresAlertStore(
        database_url,
        min_size=1,
        max_size=2,
        timeout=10,
        initialize_schema=False,
    )

    try:
        verify_database_identity(setup_store)

        created_at = time.time()

        job_id = setup_store.create_notification_job(
            event_type="pdf_processing_failure",
            notification_type="alert",
            alert_created_at=created_at,
            current_timestamp=created_at,
        )

        if job_id is None:
            stop("The real-SMTP test job could not be created.")

        print(f"Real-SMTP test job created: {job_id}")

    finally:
        setup_store.close()

    print("Starting actual notification worker for the test job...")

    recorded_attempts = run_worker(
        database_url=database_url,
        notifier=notifier,
        store_factory=PostgresAlertStore,
        job_id=job_id,
    )

    if recorded_attempts != 1:
        stop(
            "The worker did not record exactly one attempt. "
            f"Recorded count: {recorded_attempts}"
        )

    verify_store = PostgresAlertStore(
        database_url,
        min_size=1,
        max_size=2,
        timeout=10,
        initialize_schema=False,
    )

    try:
        verify_database_identity(verify_store)

        job = verify_store.get_notification_job(job_id)
        attempts = verify_store.get_notification_attempts(job_id)

        if not job:
            stop("The test notification job could not be retrieved.")

        if job["status"] != "sent":
            stop("The notification job status was not 'sent'.")

        if job["attempts"] != 1:
            stop("Expected exactly one notification attempt.")

        if job["claim_token"] is not None:
            stop("The notification job still has a claim token.")

        if job["lease_until"] is not None:
            stop("The notification job still has an active lease.")

        if job["sent_at"] is None:
            stop("The notification job has no sent_at timestamp.")

        if len(attempts) != 1 or attempts[0]["outcome"] != "sent":
            stop("The persisted SMTP delivery attempt was not successful.")

        if attempts[0]["error_code"] is not None:
            stop("A successful SMTP attempt unexpectedly contains an error code.")

        print()
        print("REAL SMTP WORKER INTEGRATION TEST: PASSED")
        print(f"Test job ID: {job_id}")
        print("Worker execution: PASSED")
        print("Notification job status: sent")
        print("Persisted attempts: 1")
        print("Claim token cleared: YES")
        print("Lease cleared: YES")
        print("SMTP notifier: REAL")
        print("Email accepted and recorded by worker: YES")
        print("Inbox receipt: MUST BE CONFIRMED MANUALLY")

    finally:
        verify_store.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("REAL SMTP WORKER INTEGRATION TEST: FAILED")
        print(f"Failure type: {type(exc).__name__}")
        traceback.print_tb(exc.__traceback__)
        print("Exception details hidden for security.")
        print("No production database was intentionally configured.")
        sys.exit(1)
