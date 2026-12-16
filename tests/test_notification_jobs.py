import pytest

from alert_store import AlertStore


@pytest.fixture
def store(tmp_path):
    db_path = tmp_path / "notification_jobs.db"
    alert_store = AlertStore(str(db_path))
    yield alert_store
    alert_store.close()


def _claim_job(store, job_id, timestamp, lease_seconds=120):
    """Claim one due job and return its claim token."""
    claimed_jobs = store.claim_notification_jobs(
        current_timestamp=timestamp,
        limit=10,
        lease_seconds=lease_seconds,
    )
    matching_jobs = [job for job in claimed_jobs if job["id"] == job_id]
    assert len(matching_jobs) == 1
    return matching_jobs[0]["claim_token"]


def _record_attempt(
    store,
    job_id,
    timestamp,
    success,
    error_code=None,
):
    """Claim the due job, then record its outcome using the claim token."""
    claim_token = _claim_job(store, job_id, timestamp)
    return store.record_job_attempt(
        job_id=job_id,
        timestamp=timestamp,
        success=success,
        claim_token=claim_token,
        error_code=error_code,
    )


def test_creates_alert_notification_job(store):
    job_id = store.create_notification_job(
        event_type="pdf_processing_failure",
        notification_type="alert",
        alert_created_at=1000,
        current_timestamp=1000,
    )

    job = store.get_notification_job(job_id)

    assert job["event_type"] == "pdf_processing_failure"
    assert job["notification_type"] == "alert"
    assert job["status"] == "pending"
    assert job["attempts"] == 0
    assert job["max_attempts"] == 3
    assert job["next_attempt_at"] == 1000


def test_creates_separate_recovery_notification_job(store):
    alert_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    recovery_id = store.create_notification_job(
        "pdf_processing_failure", "recovery", 1000, 1200
    )

    assert alert_id != recovery_id
    assert store.get_notification_job(alert_id)["notification_type"] == "alert"
    assert store.get_notification_job(recovery_id)["notification_type"] == "recovery"


def test_duplicate_job_creation_returns_existing_job(store):
    first_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    second_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1050
    )

    assert first_id == second_id


def test_only_due_pending_jobs_are_returned(store):
    due_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    store.create_notification_job(
        "authentication_failure", "alert", 1001, 1100
    )

    due_jobs = store.get_due_notification_jobs(1050)

    assert len(due_jobs) == 1
    assert due_jobs[0]["id"] == due_id


def test_first_failed_attempt_is_retried_after_one_minute(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    result = _record_attempt(
        store, job_id, 1000, False, "SMTP_TEMPORARY_FAILURE"
    )
    job = store.get_notification_job(job_id)

    assert result is True
    assert job["status"] == "pending"
    assert job["attempts"] == 1
    assert job["next_attempt_at"] == 1060
    assert store.get_due_notification_jobs(1059) == []
    assert len(store.get_due_notification_jobs(1060)) == 1


def test_second_failed_attempt_is_retried_after_five_minutes(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    assert _record_attempt(
        store, job_id, 1000, False, "SMTP_TEMPORARY_FAILURE"
    )
    assert _record_attempt(
        store, job_id, 1060, False, "SMTP_TEMPORARY_FAILURE"
    )

    job = store.get_notification_job(job_id)

    assert job["status"] == "pending"
    assert job["attempts"] == 2
    assert job["next_attempt_at"] == 1360
    assert store.get_due_notification_jobs(1359) == []
    assert len(store.get_due_notification_jobs(1360)) == 1


def test_third_failed_attempt_exhausts_retries(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    assert _record_attempt(store, job_id, 1000, False, "SMTP_FAILURE")
    assert _record_attempt(store, job_id, 1060, False, "SMTP_FAILURE")
    assert _record_attempt(store, job_id, 1360, False, "SMTP_FAILURE")

    job = store.get_notification_job(job_id)

    assert job["status"] == "failed"
    assert job["attempts"] == 3
    assert store.get_due_notification_jobs(2000) == []


def test_successful_attempt_marks_job_sent(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    result = _record_attempt(store, job_id, 1000, True)
    job = store.get_notification_job(job_id)

    assert result is True
    assert job["status"] == "sent"
    assert job["attempts"] == 1
    assert job["sent_at"] == 1000
    assert store.get_due_notification_jobs(2000) == []


def test_attempt_history_is_persisted(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    assert _record_attempt(store, job_id, 1000, False, "SMTP_FAILURE")
    assert _record_attempt(store, job_id, 1060, True)

    attempts = store.get_notification_attempts(job_id)

    assert len(attempts) == 2
    assert attempts[0]["outcome"] == "failed"
    assert attempts[1]["outcome"] == "sent"
    assert attempts[0]["attempt_number"] == 1
    assert attempts[1]["attempt_number"] == 2


def test_pending_job_survives_store_restart(tmp_path):
    db_path = str(tmp_path / "restart_test.db")
    first_store = AlertStore(db_path)

    job_id = first_store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    assert _record_attempt(
        first_store, job_id, 1000, False, "SMTP_TEMPORARY_FAILURE"
    )
    first_store.close()

    second_store = AlertStore(db_path)
    try:
        job = second_store.get_notification_job(job_id)
        assert job["status"] == "pending"
        assert job["attempts"] == 1
        assert job["next_attempt_at"] == 1060
        assert len(second_store.get_due_notification_jobs(1060)) == 1
    finally:
        second_store.close()


def test_sent_job_cannot_be_attempted_again(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    claim_token = _claim_job(store, job_id, 1000)

    assert store.record_job_attempt(
        job_id=job_id,
        timestamp=1000,
        success=True,
        claim_token=claim_token,
    )

    # The completed job cannot be claimed, and its old token cannot be reused.
    assert store.claim_notification_jobs(
        current_timestamp=1100, limit=10, lease_seconds=120
    ) == []
    result = store.record_job_attempt(
        job_id=job_id,
        timestamp=1100,
        success=False,
        claim_token=claim_token,
        error_code="SMTP_FAILURE",
    )

    assert result is False
    assert store.get_notification_job(job_id)["attempts"] == 1


def test_invalid_notification_type_is_rejected(store):
    with pytest.raises(ValueError):
        store.create_notification_job(
            "pdf_processing_failure", "invalid", 1000, 1000
        )


def test_invalid_max_attempts_is_rejected(store):
    with pytest.raises(ValueError):
        store.create_notification_job(
            "pdf_processing_failure", "alert", 1000, 1000, max_attempts=0
        )


def test_targeted_claim_only_claims_requested_job(store):
    first_job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    second_job_id = store.create_notification_job(
        "authentication_failure", "alert", 1001, 1000
    )

    claimed_jobs = store.claim_notification_jobs(
        current_timestamp=1000,
        limit=10,
        lease_seconds=120,
        job_id=second_job_id,
    )

    assert len(claimed_jobs) == 1
    assert claimed_jobs[0]["id"] == second_job_id

    first_job = store.get_notification_job(first_job_id)
    second_job = store.get_notification_job(second_job_id)

    assert first_job["claim_token"] is None
    assert first_job["lease_until"] is None

    assert second_job["claim_token"] is not None
    assert second_job["lease_until"] == 1120

def test_worker_can_claim_due_notification_job(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    claimed_jobs = store.claim_notification_jobs(
        current_timestamp=1000,
        limit=10,
        lease_seconds=120,
    )

    assert len(claimed_jobs) == 1
    assert claimed_jobs[0]["id"] == job_id
    assert claimed_jobs[0]["claim_token"]
    assert claimed_jobs[0]["lease_until"] == 1120


def test_active_lease_prevents_second_worker_claiming_same_job(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    first_claim = store.claim_notification_jobs(
        current_timestamp=1000, limit=10, lease_seconds=120
    )
    second_claim = store.claim_notification_jobs(
        current_timestamp=1050, limit=10, lease_seconds=120
    )

    assert len(first_claim) == 1
    assert first_claim[0]["id"] == job_id
    assert second_claim == []


def test_expired_lease_allows_another_worker_to_reclaim_job(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    first_claim = store.claim_notification_jobs(
        current_timestamp=1000, limit=10, lease_seconds=120
    )
    second_claim = store.claim_notification_jobs(
        current_timestamp=1121, limit=10, lease_seconds=120
    )

    assert len(first_claim) == 1
    assert len(second_claim) == 1
    assert first_claim[0]["id"] == job_id
    assert second_claim[0]["id"] == job_id
    assert first_claim[0]["claim_token"] != second_claim[0]["claim_token"]
    assert second_claim[0]["lease_until"] == 1241


def test_old_worker_token_is_rejected_after_job_is_reclaimed(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    first_claim = store.claim_notification_jobs(
        current_timestamp=1000, limit=1, lease_seconds=120
    )
    second_claim = store.claim_notification_jobs(
        current_timestamp=1120, limit=1, lease_seconds=120
    )

    assert len(first_claim) == 1
    assert len(second_claim) == 1

    stale_result = store.record_job_attempt(
        job_id=job_id,
        timestamp=1120,
        success=False,
        claim_token=first_claim[0]["claim_token"],
        error_code="STALE_WORKER",
    )
    current_result = store.record_job_attempt(
        job_id=job_id,
        timestamp=1120,
        success=True,
        claim_token=second_claim[0]["claim_token"],
    )

    assert stale_result is False
    assert current_result is True
    job = store.get_notification_job(job_id)
    assert job["status"] == "sent"
    assert job["attempts"] == 1
    attempts = store.get_notification_attempts(job_id)
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "sent"


def test_expired_lease_cannot_record_attempt_without_reclaim(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )
    claim_token = _claim_job(store, job_id, 1000, lease_seconds=120)

    result = store.record_job_attempt(
        job_id=job_id,
        timestamp=1120,
        success=False,
        claim_token=claim_token,
        error_code="LEASE_EXPIRED",
    )

    assert result is False
    job = store.get_notification_job(job_id)
    assert job["status"] == "pending"
    assert job["attempts"] == 0
    assert store.get_notification_attempts(job_id) == []


def test_empty_claim_token_is_rejected(store):
    job_id = store.create_notification_job(
        "pdf_processing_failure", "alert", 1000, 1000
    )

    with pytest.raises(ValueError, match="claim_token"):
        store.record_job_attempt(
            job_id=job_id,
            timestamp=1000,
            success=True,
            claim_token="",
        )

def test_cleanup_deletes_old_terminal_jobs_and_attempt_history(store):
    job_id = store.create_notification_job(
        event_type="retention_sent",
        notification_type="alert",
        alert_created_at=100,
        current_timestamp=100,
    )

    _record_attempt(store, job_id, 110, success=True)

    result = store.cleanup_retention(
        current_timestamp=1000,
        event_retention_seconds=100,
        notification_retention_seconds=500,
        batch_size=500,
    )

    assert result["notification_jobs_deleted"] == 1
    assert result["notification_attempts_deleted"] == 1


def test_cleanup_preserves_pending_notification_jobs(store):
    job_id = store.create_notification_job(
        event_type="retention_pending",
        notification_type="alert",
        alert_created_at=100,
        current_timestamp=100,
    )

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
    assert job["id"] == job_id
    assert job["status"] == "pending"

def test_cleanup_preserves_recently_sent_notification_job(store):
    job_id = store.create_notification_job(
        event_type="retention_recent_sent",
        notification_type="alert",
        alert_created_at=900,
        current_timestamp=900,
    )

    _record_attempt(store, job_id, 950, success=True)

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
    assert job["status"] == "sent"

def test_cleanup_deletes_old_terminal_failed_job(store):
    job_id = store.create_notification_job(
        event_type="retention_failed",
        notification_type="alert",
        alert_created_at=100,
        current_timestamp=100,
        max_attempts=1,
    )

    _record_attempt(store, job_id, 110, success=False)

    job = store.get_notification_job(job_id)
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
    job_id = store.create_notification_job(
        event_type="retention_leased",
        notification_type="alert",
        alert_created_at=100,
        current_timestamp=100,
    )

    claimed = store.claim_notification_jobs(
        100,
        limit=10,
        lease_seconds=120,
    )

    assert any(job["id"] == job_id for job in claimed)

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
    assert job["claim_token"] is not None

def test_cleanup_respects_notification_job_batch_size(store):
    job_ids = []

    for index in range(3):
        job_id = store.create_notification_job(
            event_type=f"retention_batch_{index}",
            notification_type="alert",
            alert_created_at=100,
            current_timestamp=100,
        )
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
