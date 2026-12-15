"""Opt-in PostgreSQL integration tests for PostgresAlertStore.

Set all four variables only after creating an isolated Neon test branch/database:
  DOCMIND_TEST_DATABASE_URL
  DOCMIND_TEST_DATABASE_NAME
  DOCMIND_TEST_DATABASE_HOST
  DOCMIND_TEST_DATABASE_CONFIRM=I_VERIFIED_THIS_IS_AN_ISOLATED_TEST_DATABASE

The suite checks the configured host/database name before opening a pool, then
checks the connected database name and role before creating/migrating tables.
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
from tests.test_notification_jobs import _record_attempt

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

    connection_options = conninfo_to_dict(DATABASE_URL)
    configured_host = connection_options.get("host", "")
    if configured_host.strip().lower() != EXPECTED_DATABASE_HOST.strip().lower():
        raise RuntimeError(
            "Refusing PostgreSQL tests: connection hostname does not match "
            "DOCMIND_TEST_DATABASE_HOST"
        )

    configured_database_name = connection_options.get("dbname", "")
    if configured_database_name != EXPECTED_DATABASE_NAME:
        raise RuntimeError(
            "Refusing PostgreSQL tests: configured database name does not match "
            "DOCMIND_TEST_DATABASE_NAME"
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

        if actual_role != "docmind_pr08_test":
            raise RuntimeError(
                "Refusing PostgreSQL tests: connected role is not "
                "docmind_pr08_test"
            )

        instance.initialize_schema()
        yield instance
    finally:
        instance.close()


def unique_event():
    return f"test_{uuid.uuid4().hex}"


def test_initializes_required_tables(store):
    expected = {
        "alert_events",
        "alert_event_resets",
        "alerts",
        "notification_jobs",
        "notification_attempts",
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


def test_reset_event_streak_preserves_history_and_excludes_prior_events(store):
    event = unique_event()
    store.record_event(event, 100)
    store.record_event(event, 110)

    store.reset_event_streak(event, 120)

    assert store.get_events(event) == [100, 110]
    assert store.get_events_since_reset(event) == []


def test_reset_event_streak_includes_later_event_with_same_timestamp(store):
    event = unique_event()
    store.record_event(event, 120)

    store.reset_event_streak(event, 120)
    store.record_event(event, 120)

    assert store.get_events_since_reset(event) == [120]
    assert store.get_events(event) == [120, 120]


def test_reset_event_streak_isolated_by_event_type(store):
    first, second = unique_event(), unique_event()
    store.record_event(first, 100)
    store.record_event(second, 100)

    store.reset_event_streak(first, 110)

    assert store.get_events_since_reset(first) == []
    assert store.get_events_since_reset(second) == [100]


def test_reset_event_streak_boundary_persists_in_database(store):
    event = unique_event()
    store.record_event(event, 100)
    store.reset_event_streak(event, 110)
    store.record_event(event, 120)

    # Read through a separate store instance to verify that the reset
    # boundary is database-persisted rather than held in process memory.
    second_store = PostgresAlertStore(
        DATABASE_URL, min_size=1, max_size=2, timeout=10
    )
    try:
        assert second_store.get_events_since_reset(event) == [120]
    finally:
        second_store.close()


def test_concurrent_event_record_and_streak_reset_are_serialized(store):
    """A racing event is either before or after the reset, never half-applied."""
    event = unique_event()
    barrier = threading.Barrier(2)

    def record():
        barrier.wait(timeout=5)
        store.record_event(event, 200)

    def reset():
        barrier.wait(timeout=5)
        store.reset_event_streak(event, 200)

    with ThreadPoolExecutor(max_workers=2) as executor:
        record_future = executor.submit(record)
        reset_future = executor.submit(reset)
        record_future.result(timeout=15)
        reset_future.result(timeout=15)

    assert store.get_events(event) == [200]

    events_since_reset = store.get_events_since_reset(event)
    assert events_since_reset in ([], [200])

    # The event must be durably present. Depending on which transaction gets
    # the per-event advisory lock first, it is either before the reset boundary
    # (excluded) or after it (included).
    assert store.get_events(event) == [200]
    assert store.get_events_since_reset(event) in ([], [200])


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
            timestamp,
            limit=10,
            lease_seconds=120,
            job_id=job_id,
        )
        job = next(item for item in claimed if item["id"] == job_id)
        assert store.record_job_attempt(
            job_id, timestamp, False, job["claim_token"], "SMTP_FAILURE"
        ) is True
        saved = store.get_notification_job(job_id)
        assert saved["status"] == "pending"
        assert saved["next_attempt_at"] == expected_next

    claimed = store.claim_notification_jobs(
        1360,
        limit=10,
        lease_seconds=120,
        job_id=job_id,
    )

    job = next(item for item in claimed if item["id"] == job_id)
    assert store.record_job_attempt(
        job_id, 1360, False, job["claim_token"], "SMTP_FAILURE"
    ) is True
    saved = store.get_notification_job(job_id)
    assert saved["status"] == "failed"
    assert saved["attempts"] == 3
    assert len(store.get_notification_attempts(job_id)) == 3

def test_targeted_claim_only_claims_requested_job(store):
    first_event = unique_event()
    second_event = unique_event()

    first_job_id = store.create_notification_job(
        first_event, "alert", 1000, 1000
    )
    second_job_id = store.create_notification_job(
        second_event, "alert", 1000, 1000
    )

    claimed = store.claim_notification_jobs(
        1000,
        limit=10,
        lease_seconds=120,
        job_id=second_job_id,
    )

    assert [job["id"] for job in claimed] == [second_job_id]

    first_job = store.get_notification_job(first_job_id)
    second_job = store.get_notification_job(second_job_id)

    assert first_job["claim_token"] is None
    assert first_job["lease_until"] is None

    assert second_job["claim_token"] is not None
    assert second_job["lease_until"] == 1120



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


def test_event_recorded_before_reset_is_excluded_from_new_streak(store):
    event = unique_event()

    # First transaction: record the event.
    store.record_event(event, 100)

    # Second transaction: reset the streak.
    store.reset_event_streak(event, 200)

    # Historical data must remain intact.
    assert store.get_events(event) == [100]

    # The earlier event must not count towards the new streak.
    assert store.get_events_since_reset(event) == []


def test_event_recorded_after_reset_is_included_in_new_streak(store):
    event = unique_event()

    # First transaction: establish the reset boundary.
    store.reset_event_streak(event, 200)

    # Second transaction: record an event at the exact reset timestamp.
    store.record_event(event, 200)

    # The new event must count because its database ID is after the
    # reset boundary, even though its timestamp equals reset_at.
    assert store.get_events_since_reset(event) == [200]


def test_cleanup_retains_current_streak_and_deletes_old_pre_reset_events(store):
    event = unique_event()

    store.record_event(event, 100)
    store.record_event(event, 110)
    store.reset_event_streak(event, 120)
    store.record_event(event, 130)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=900,
        batch_size=500,
    )

    assert result["events_deleted"] >= 2
    assert store.get_events(event) == [130]
    assert store.get_events_since_reset(event) == [130]


def test_cleanup_preserves_events_without_reset_boundary(store):
    event = unique_event()

    store.record_event(event, 100)
    store.record_event(event, 110)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=900,
        batch_size=500,
    )

    assert result["events_deleted"] == 0
    assert store.get_events(event) == [100, 110]


def test_cleanup_deletes_old_sent_job_and_attempt_history(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 100, 100)

    claimed = store.claim_notification_jobs(
        100,
        limit=10,
        lease_seconds=120,
        job_id=job_id,
    )
    job = next(item for item in claimed if item["id"] == job_id)

    assert store.record_job_attempt(
        job_id, 110, True, job["claim_token"]
    ) is True

    assert len(store.get_notification_attempts(job_id)) == 1

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] >= 1
    assert result["notification_attempts_deleted"] >= 1
    assert store.get_notification_attempts(job_id) == []
    assert store.get_notification_job(job_id) is None

def test_cleanup_preserves_pending_notification_job(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 100, 100)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] == 0
    assert result["notification_attempts_deleted"] == 0

    job = store.get_notification_job(job_id)
    assert job is not None
    assert job["status"] == "pending"


def test_cleanup_preserves_recently_sent_notification_job(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 900, 900)

    claimed = store.claim_notification_jobs(
        900, limit=10, lease_seconds=120
    )
    job = next(item for item in claimed if item["id"] == job_id)

    assert store.record_job_attempt(
        job_id, 950, True, job["claim_token"]
    ) is True

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] == 0
    assert result["notification_attempts_deleted"] == 0

    saved = store.get_notification_job(job_id)
    assert saved is not None
    assert saved["status"] == "sent"


def test_cleanup_deletes_old_terminal_failed_job(store):
    event = unique_event()
    job_id = store.create_notification_job(
        event, "alert", 100, 100, max_attempts=1
    )

    _record_attempt(store, job_id, 110, success=False)

    job = store.get_notification_job(job_id)
    assert job is not None
    assert job["status"] == "failed"

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] == 1
    assert store.get_notification_job(job_id) is None


def test_cleanup_preserves_leased_notification_job(store):
    event = unique_event()
    job_id = store.create_notification_job(event, "alert", 100, 100)

    claimed = store.claim_notification_jobs(
        1360,
        limit=10,
        lease_seconds=120,
        job_id=job_id,
    )
    claimed_job = next(job for job in claimed if job["id"] == job_id)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] == 0

    job = store.get_notification_job(job_id)
    assert job is not None
    assert job["status"] == "pending"
    assert job["claim_token"] == claimed_job["claim_token"]
    assert job["claim_token"] is not None


def test_cleanup_respects_notification_job_batch_size(store):
    # Clear eligible terminal-job residue from earlier runs in this isolated
    # test database so the batch assertion measures only this test's jobs.
    store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=10000,
    )

    job_ids = []
    for index in range(3):
        event = unique_event()
        job_id = store.create_notification_job(event, "alert", 100, 100)
        _record_attempt(store, job_id, 110, success=True)
        job_ids.append(job_id)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=2,
    )

    assert result["notification_jobs_deleted"] == 2

    remaining = [
        job_id
        for job_id in job_ids
        if store.get_notification_job(job_id) is not None
    ]
    assert len(remaining) == 1


def test_cleanup_respects_event_batch_size(store):
    # Clear eligible pre-reset event residue from earlier runs in this
    # isolated test database so the batch assertion is deterministic.
    store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=900,
        batch_size=10000,
    )

    event = unique_event()
    for timestamp in (100, 110, 120, 130, 140):
        store.record_event(event, timestamp)

    store.reset_event_streak(event, 150)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=900,
        batch_size=2,
    )

    assert result["events_deleted"] == 2
    assert len(store.get_events(event)) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"current_timestamp": float("nan")},
        {"event_retention_seconds": -1},
        {"notification_retention_seconds": -1},
        {"batch_size": 0},
        {"batch_size": -1},
    ],
)
def test_cleanup_rejects_invalid_parameters(store, kwargs):
    arguments = {
        "current_timestamp": 1000,
        "event_retention_seconds": 100,
        "notification_retention_seconds": 500,
        "batch_size": 500,
    }
    arguments.update(kwargs)

    with pytest.raises(ValueError):
        store.cleanup_retention(**arguments)
