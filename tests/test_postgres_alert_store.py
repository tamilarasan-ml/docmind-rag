"""Opt-in PostgreSQL integration tests for PostgresAlertStore.

Set all four variables only after creating an isolated Neon test branch/database:
  DOCMIND_TEST_DATABASE_URL
  DOCMIND_TEST_DATABASE_NAME
  DOCMIND_TEST_DATABASE_HOST
  DOCMIND_TEST_DATABASE_CONFIRM=I_VERIFIED_THIS_IS_AN_ISOLATED_TEST_DATABASE

The suite checks the connected database name before creating/migrating tables.
It never DROP or TRUNCATE tables; unique event names isolate test records.

Run: pytest -q tests/test_postgres_alert_store.py
"""

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from psycopg.conninfo import conninfo_to_dict

from postgres_alert_store import PostgresAlertStore

DATABASE_URL = os.getenv("DOCMIND_TEST_DATABASE_URL")
EXPECTED_DATABASE_NAME = os.getenv("DOCMIND_TEST_DATABASE_NAME")
EXPECTED_DATABASE_HOST = os.getenv("DOCMIND_TEST_DATABASE_HOST")
DATABASE_CONFIRMATION = os.getenv("DOCMIND_TEST_DATABASE_CONFIRM")
REQUIRED_CONFIRMATION = "I_VERIFIED_THIS_IS_AN_ISOLATED_TEST_DATABASE"
pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="Set DOCMIND_TEST_DATABASE_URL to an isolated PostgreSQL test database",
)


def _validate_test_database_configuration():
    if DATABASE_CONFIRMATION != REQUIRED_CONFIRMATION:
        raise RuntimeError(
            "Refusing PostgreSQL tests: set DOCMIND_TEST_DATABASE_CONFIRM="
            f"{REQUIRED_CONFIRMATION} only after verifying the isolated test database"
        )
    if not EXPECTED_DATABASE_NAME or not EXPECTED_DATABASE_NAME.strip():
        raise RuntimeError(
            "Refusing PostgreSQL tests: DOCMIND_TEST_DATABASE_NAME must contain "
            "the exact expected database name"
        )
    if not EXPECTED_DATABASE_HOST or not EXPECTED_DATABASE_HOST.strip():
        raise RuntimeError(
            "Refusing PostgreSQL tests: DOCMIND_TEST_DATABASE_HOST must contain "
            "the exact isolated Neon endpoint hostname"
        )

    # Compare the configured connection target without printing the URL or
    # credentials. Neon branches normally have distinct endpoint hostnames.
    configured_host = conninfo_to_dict(DATABASE_URL).get("host", "")
    if configured_host.strip().lower() != EXPECTED_DATABASE_HOST.strip().lower():
        raise RuntimeError(
            "Refusing PostgreSQL tests: connection hostname does not match "
            "DOCMIND_TEST_DATABASE_HOST"
        )


@pytest.fixture
def store():
    _validate_test_database_configuration()
    instance = PostgresAlertStore(
        DATABASE_URL, min_size=1, max_size=6, timeout=10
    )
    try:
        with instance.pool.connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT current_database() AS database_name")
                actual_database_name = cursor.fetchone()["database_name"]

                cursor.execute("SELECT current_user AS role_name")
                actual_role = cursor.fetchone()["role_name"]

        if actual_database_name != EXPECTED_DATABASE_NAME:
            raise RuntimeError(
                "Refusing PostgreSQL tests: connected database name does not "
                "match DOCMIND_TEST_DATABASE_NAME"
            )

        if actual_role != "docmind_test_app":
            raise RuntimeError(
                "Refusing PostgreSQL tests: connected role is not "
                "docmind_test_app"
            )

        instance.initialize_schema()
        yield instance
    finally:
        instance.close()


def unique_event():
    return f"test_{uuid.uuid4().hex}"


def test_initializes_required_tables(store):
    expected = {
        "alert_events", "alerts", "notification_jobs", "notification_attempts"
    }
    with store.pool.connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = current_schema()
                  AND table_name = ANY(%s)
                """,
                (list(expected),),
            )
            actual = {row["table_name"] for row in cursor.fetchall()}
    assert actual == expected


def test_event_persistence_and_chronological_order(store):
    event = unique_event()
    for timestamp in (30, 10, 20):
        store.record_event(event, timestamp)
    assert store.get_events(event) == [10, 20, 30]


def test_prune_events_respects_sliding_window(store):
    event = unique_event()
    for timestamp in (100, 150, 200):
        store.record_event(event, timestamp)
    store.prune_events(event, current_timestamp=200, window_seconds=50)
    assert store.get_events(event) == [150, 200]


def test_event_types_are_isolated(store):
    first, second = unique_event(), unique_event()
    store.record_event(first, 1)
    store.record_event(second, 2)
    assert store.get_events(first) == [1]
    assert store.get_events(second) == [2]


def test_alert_activation_deduplication_and_recovery(store):
    event = unique_event()
    assert store.activate_alert(event, "SEV-2", 100) is True
    assert store.activate_alert(event, "SEV-2", 110) is False
    assert store.get_alert(event)["status"] == "active"
    assert store.mark_recovered(event, 120) is True
    assert store.mark_recovered(event, 130) is False
    alert = store.get_alert(event)
    assert alert["status"] == "recovered"
    assert alert["recovered_at"] == 120



def test_concurrent_first_activation_creates_only_one_active_alert(store):
    event = unique_event()
    barrier = threading.Barrier(2)

    def activate(timestamp):
        barrier.wait(timeout=5)
        return store.activate_alert(event, "SEV-1", timestamp)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(activate, 100),
            executor.submit(activate, 101),
        ]
        outcomes = [future.result(timeout=15) for future in futures]

    assert sorted(outcomes) == [False, True]
    alert = store.get_alert(event)
    assert alert is not None
    assert alert["status"] == "active"

def test_recovered_alert_can_be_activated_again(store):
    event = unique_event()
    assert store.activate_alert(event, "SEV-1", 100) is True
    assert store.mark_recovered(event, 110) is True
    assert store.activate_alert(event, "SEV-1", 120) is True
    alert = store.get_alert(event)
    assert alert["status"] == "active"
    assert alert["created_at"] == 120
    assert alert["recovered_at"] is None


def test_duplicate_notification_job_creation_returns_same_id(store):
    event = unique_event()
    first = store.create_notification_job(event, "alert", 100, 100)
    second = store.create_notification_job(event, "alert", 100, 200)
    assert first == second


def test_alert_and_recovery_jobs_are_distinct(store):
    event = unique_event()
    alert_id = store.create_notification_job(event, "alert", 100, 100)
    recovery_id = store.create_notification_job(event, "recovery", 100, 200)
    assert alert_id != recovery_id
    assert store.get_notification_job(alert_id)["notification_type"] == "alert"
    assert store.get_notification_job(recovery_id)["notification_type"] == "recovery"


def test_failed_job_retry_schedule_and_exhaustion(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 1000, 1000)

    for timestamp, expected_next in ((1000, 1060), (1060, 1360)):
        claimed = store.claim_notification_jobs(
            timestamp, limit=10, lease_seconds=120
        )
        job = next(item for item in claimed if item["id"] == job_id)
        assert store.record_job_attempt(
            job_id, timestamp, False, job["claim_token"], "SMTP_FAILURE"
        ) is True
        saved = store.get_notification_job(job_id)
        assert saved["status"] == "pending"
        assert saved["next_attempt_at"] == expected_next

    claimed = store.claim_notification_jobs(1360, limit=10, lease_seconds=120)
    job = next(item for item in claimed if item["id"] == job_id)
    assert store.record_job_attempt(
        job_id, 1360, False, job["claim_token"], "SMTP_FAILURE"
    ) is True
    saved = store.get_notification_job(job_id)
    assert saved["status"] == "failed"
    assert saved["attempts"] == 3
    assert len(store.get_notification_attempts(job_id)) == 3


def test_successful_delivery_marks_job_sent_and_clears_lease(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 1000, 1000)
    claimed = store.claim_notification_jobs(1000, limit=10, lease_seconds=120)
    job = next(item for item in claimed if item["id"] == job_id)

    assert store.record_job_attempt(
        job_id, 1010, True, job["claim_token"]
    ) is True
    saved = store.get_notification_job(job_id)
    assert saved["status"] == "sent"
    assert saved["sent_at"] == 1010
    assert saved["claim_token"] is None
    assert saved["lease_until"] is None
    assert store.get_notification_attempts(job_id)[0]["outcome"] == "sent"


def test_expired_lease_reclaim_rejects_stale_worker(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 1000, 1000)
    first = store.claim_notification_jobs(1000, limit=10, lease_seconds=30)
    old_job = next(item for item in first if item["id"] == job_id)
    second = store.claim_notification_jobs(1030, limit=10, lease_seconds=30)
    new_job = next(item for item in second if item["id"] == job_id)

    assert new_job["claim_token"] != old_job["claim_token"]
    assert store.record_job_attempt(
        job_id, 1031, True, old_job["claim_token"]
    ) is False
    assert store.record_job_attempt(
        job_id, 1031, True, new_job["claim_token"]
    ) is True


def test_two_workers_claim_different_jobs_concurrently(store):
    event_names = [unique_event(), unique_event()]
    job_ids = [
        store.create_notification_job(event, "alert", 1000, 1000)
        for event in event_names
    ]
    barrier = threading.Barrier(2)

    def claim_one():
        barrier.wait(timeout=5)
        return store.claim_notification_jobs(1000, limit=1, lease_seconds=120)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(claim_one) for _ in range(2)]
        batches = [future.result(timeout=15) for future in futures]

    claimed_ids = [job["id"] for batch in batches for job in batch]
    assert len(claimed_ids) == 2
    assert set(claimed_ids) == set(job_ids)
    assert len(set(claimed_ids)) == 2


def test_invalid_inputs_are_rejected(store):
    with pytest.raises(ValueError):
        store.record_event("", 100)
    with pytest.raises(ValueError):
        store.record_event(unique_event(), float("nan"))
    with pytest.raises(ValueError):
        store.claim_notification_jobs(100, limit=0)
    with pytest.raises(ValueError):
        store.claim_notification_jobs(100, lease_seconds=0)
    with pytest.raises(ValueError):
        store.create_notification_job(unique_event(), "unknown", 100, 100)
