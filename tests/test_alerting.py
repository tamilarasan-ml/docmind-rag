
from unittest.mock import Mock

import pytest

from alerting import AlertManager
from alert_store import AlertStore


@pytest.fixture
def notifier():
    return Mock()


@pytest.fixture
def clock():
    # A controllable clock keeps tests deterministic.
    return Mock(return_value=300)


@pytest.fixture
def store(tmp_path):
    alert_store = AlertStore(str(tmp_path / "alerts.db"))
    yield alert_store
    alert_store.close()


@pytest.fixture
def manager(notifier, store, clock):
    return AlertManager(
        notifier=notifier,
        store=store,
        clock=clock,
        rules={
            "pdf_processing_failure": {
                "threshold": 3,
                "window_seconds": 600,
                "severity": "SEV-2",
            }
        },
    )


def process_pending(manager, timestamp):
    """Deliver queued jobs using deterministic claim and completion times."""
    manager.clock.return_value = timestamp
    return manager.process_pending_notifications(timestamp=timestamp)


def test_alert_is_not_sent_before_threshold(manager, notifier):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)

    assert notifier.send_alert.call_count == 0


def test_alert_job_is_queued_when_threshold_is_reached(
    manager, notifier, store
):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)
    manager.record_event("pdf_processing_failure", timestamp=300)

    jobs = store.get_due_notification_jobs(current_timestamp=300)

    assert notifier.send_alert.call_count == 0
    assert len(jobs) == 1
    assert jobs[0]["event_type"] == "pdf_processing_failure"
    assert jobs[0]["notification_type"] == "alert"
    assert jobs[0]["status"] == "pending"
    assert jobs[0]["attempts"] == 0


def test_events_outside_sliding_window_are_not_counted(manager, notifier):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)
    manager.record_event("pdf_processing_failure", timestamp=800)

    assert notifier.send_alert.call_count == 0


def test_duplicate_alert_job_is_suppressed(manager, notifier, store):
    for timestamp in (100, 200, 300, 400, 500, 600):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

    jobs = store.get_due_notification_jobs(current_timestamp=600)

    assert notifier.send_alert.call_count == 0
    assert len(jobs) == 1
    assert jobs[0]["status"] == "pending"


def test_recovery_notification_is_queued_after_alert_clears(
    manager, notifier, store
):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

    manager.evaluate_recovery(
        "pdf_processing_failure",
        timestamp=1000,
    )

    jobs = store.get_due_notification_jobs(current_timestamp=1000)
    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "recovered"
    assert notifier.send_alert.call_count == 0
    assert notifier.send_recovery.call_count == 0
    assert len(jobs) == 2
    assert {job["notification_type"] for job in jobs} == {
        "alert",
        "recovery",
    }
    assert all(job["status"] == "pending" for job in jobs)


def test_notification_failure_does_not_interrupt_application(
    manager, notifier
):
    notifier.send_alert.side_effect = RuntimeError("SMTP unavailable")

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

    process_pending(manager, 300)

    assert notifier.send_alert.call_count == 1


def test_sensitive_document_content_is_not_in_alert(
    manager, notifier
):
    sensitive_text = "CONFIDENTIAL CUSTOMER ACCOUNT 123456"

    for timestamp in (100, 200, 300):
        manager.record_event(
            "pdf_processing_failure",
            timestamp=timestamp,
            metadata={"document_text": sensitive_text},
        )

    process_pending(manager, 300)

    alert_message = str(notifier.send_alert.call_args)

    assert sensitive_text not in alert_message
    assert "document_text" not in alert_message


def test_alert_state_is_persisted(manager, store):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    process_pending(manager, 300)

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "active"
    assert alert["severity"] == "SEV-2"
    assert alert["notification_status"] == "sent"
    assert alert["notification_attempts"] == 1


def test_failed_notification_status_is_persisted(
    manager, notifier, store
):
    notifier.send_alert.side_effect = RuntimeError("SMTP unavailable")

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    process_pending(manager, 300)

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "active"
    assert alert["notification_status"] == "failed"
    assert alert["notification_attempts"] == 1


def test_recovery_state_is_persisted(manager, notifier, store):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    manager.evaluate_recovery(
        "pdf_processing_failure",
        timestamp=1000,
    )

    process_pending(manager, 1000)

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "recovered"
    assert alert["recovered_at"] == 1000
    assert notifier.send_recovery.call_count == 1


def test_active_alert_suppresses_duplicate_after_manager_restart(
    notifier, store, clock
):
    rules = {
        "pdf_processing_failure": {
            "threshold": 3,
            "window_seconds": 600,
            "severity": "SEV-2",
        }
    }

    first_manager = AlertManager(notifier, rules, store, clock=clock)

    for timestamp in (100, 200, 300):
        first_manager.record_event("pdf_processing_failure", timestamp)

    second_manager = AlertManager(notifier, rules, store, clock=clock)
    second_manager.record_event("pdf_processing_failure", 400)

    process_pending(first_manager, 400)

    assert notifier.send_alert.call_count == 1


def test_successful_delivery_records_time_after_smtp_returns(
    notifier, store, clock
):
    manager = AlertManager(
        notifier=notifier,
        store=store,
        clock=clock,
        rules={
            "pdf_processing_failure": {
                "threshold": 3,
                "window_seconds": 600,
                "severity": "SEV-2",
            }
        },
    )

    # SMTP completes at 310, after the job is claimed at 300.
    clock.return_value = 310

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    manager.process_pending_notifications(timestamp=300)

    alert = store.get_alert("pdf_processing_failure")
    job = store.get_notification_job(1)

    assert notifier.send_alert.call_count == 1
    assert job["status"] == "sent"
    assert job["last_attempt_at"] == 310
    assert alert["last_notification_attempt"] == 310


def test_slow_smtp_delivery_cannot_record_result_after_lease_expires(
    notifier, store, clock
):
    manager = AlertManager(
        notifier=notifier,
        store=store,
        clock=clock,
        rules={
            "pdf_processing_failure": {
                "threshold": 3,
                "window_seconds": 600,
                "severity": "SEV-2",
            }
        },
    )

    # The job is claimed at 300 with a 120-second lease (expires at 420).
    # Simulate SMTP taking longer than the lease.
    notifier.send_alert.side_effect = lambda **kwargs: setattr(
        clock, "return_value", 421
    )

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    manager.process_pending_notifications(timestamp=300)

    alert = store.get_alert("pdf_processing_failure")
    job = store.get_notification_job(1)

    assert notifier.send_alert.call_count == 1
    assert job["status"] == "pending"
    assert job["attempts"] == 0
    assert job["last_attempt_at"] is None
    assert job["claim_token"] is not None
    assert job["lease_until"] == 420
    assert alert["notification_status"] == "pending"
    assert alert["notification_attempts"] == 0


@pytest.fixture
def streak_manager(notifier, store, clock):
    return AlertManager(
        notifier=notifier,
        store=store,
        clock=clock,
        rules={
            "authentication_failure": {
                "threshold": 5,
                "window_seconds": 300,
                "severity": "SEV-2",
                "detection_mode": "consecutive_failures",
            },
            "citation_grounding_regression": {
                "threshold": 2,
                "window_seconds": 0,
                "severity": "SEV-2",
                "detection_mode": "consecutive_evaluation_failures",
            },
            "pdf_processing_failure": {
                "threshold": 3,
                "window_seconds": 600,
                "severity": "SEV-2",
                "detection_mode": "sliding_window",
            },
            "security_isolation_incident": {
                "threshold": 1,
                "window_seconds": 0,
                "severity": "SEV-1",
                "detection_mode": "immediate_confirmed_incident",
            },
        },
    )


def test_authentication_alert_requires_five_consecutive_failures(
    streak_manager, notifier
):
    for timestamp in (10, 20, 30, 40):
        streak_manager.record_event("authentication_failure", timestamp)

    assert notifier.send_alert.call_count == 0

    streak_manager.record_event("authentication_failure", 50)

    process_pending(streak_manager, 50)

    assert notifier.send_alert.call_count == 1


def test_successful_authentication_resets_only_authentication_streak(
    streak_manager, notifier, store
):
    for timestamp in (10, 20, 30, 40):
        streak_manager.record_event("authentication_failure", timestamp)

    streak_manager.record_event("pdf_processing_failure", 40)

    streak_manager.record_success("authentication_failure", 50)

    assert store.get_events_since_reset("authentication_failure") == []
    assert store.get_events("authentication_failure") == [10, 20, 30, 40]
    assert store.get_events_since_reset("pdf_processing_failure") == [40]


def test_five_authentication_failures_after_success_activate_new_alert(
    streak_manager, notifier
):
    for timestamp in (10, 20, 30, 40):
        streak_manager.record_event("authentication_failure", timestamp)

    streak_manager.record_success("authentication_failure", 50)

    for timestamp in (60, 70, 80, 90):
        streak_manager.record_event("authentication_failure", timestamp)

    assert notifier.send_alert.call_count == 0

    streak_manager.record_event("authentication_failure", 100)

    process_pending(streak_manager, 100)

    assert notifier.send_alert.call_count == 1


def test_successful_authentication_recovers_active_authentication_alert(
    streak_manager, notifier, store
):
    for timestamp in (10, 20, 30, 40, 50):
        streak_manager.record_event("authentication_failure", timestamp)

    streak_manager.record_success("authentication_failure", 60)

    process_pending(streak_manager, 60)

    alert = store.get_alert("authentication_failure")

    assert alert["status"] == "recovered"
    assert alert["recovered_at"] == 60
    assert notifier.send_alert.call_count == 1
    assert notifier.send_recovery.call_count == 1


def test_authentication_streak_resets_persistently_across_manager_restart(
    notifier, store, clock
):
    rules = {
        "authentication_failure": {
            "threshold": 5,
            "window_seconds": 300,
            "severity": "SEV-2",
            "detection_mode": "consecutive_failures",
        }
    }

    first = AlertManager(notifier, rules, store, clock=clock)

    for timestamp in (10, 20, 30):
        first.record_event("authentication_failure", timestamp)

    first.record_success("authentication_failure", 40)

    second = AlertManager(notifier, rules, store, clock=clock)

    for timestamp in (50, 60, 70, 80):
        second.record_event("authentication_failure", timestamp)

    assert notifier.send_alert.call_count == 0

    second.record_event("authentication_failure", 90)

    process_pending(second, 90)

    assert notifier.send_alert.call_count == 1


def test_two_consecutive_failed_evaluations_activate_alert(
    streak_manager, notifier
):
    streak_manager.record_event("citation_grounding_regression", 100)

    assert notifier.send_alert.call_count == 0

    streak_manager.record_event("citation_grounding_regression", 200)

    process_pending(streak_manager, 200)

    assert notifier.send_alert.call_count == 1


def test_successful_evaluation_resets_only_evaluation_streak(
    streak_manager, notifier, store
):
    streak_manager.record_event("citation_grounding_regression", 100)

    streak_manager.record_success("citation_grounding_regression", 150)

    assert store.get_events_since_reset("citation_grounding_regression") == []
    assert store.get_events("citation_grounding_regression") == [100]
    assert store.get_events_since_reset("authentication_failure") == []


def test_successful_evaluation_recovers_active_quality_alert(
    streak_manager, notifier, store
):
    for timestamp in (100, 200):
        streak_manager.record_event("citation_grounding_regression", timestamp)

    streak_manager.record_success("citation_grounding_regression", 250)

    process_pending(streak_manager, 250)

    alert = store.get_alert("citation_grounding_regression")

    assert alert["status"] == "recovered"
    assert alert["recovered_at"] == 250
    assert notifier.send_alert.call_count == 1
    assert notifier.send_recovery.call_count == 1


def test_evaluation_failure_streak_survives_manager_restart(
    notifier, store, clock
):
    rules = {
        "citation_grounding_regression": {
            "threshold": 2,
            "window_seconds": 0,
            "severity": "SEV-2",
            "detection_mode": "consecutive_evaluation_failures",
        }
    }

    first = AlertManager(notifier, rules, store, clock=clock)

    first.record_event("citation_grounding_regression", 100)

    second = AlertManager(notifier, rules, store, clock=clock)

    second.record_event("citation_grounding_regression", 200)

    process_pending(second, 200)

    assert notifier.send_alert.call_count == 1


def test_sliding_window_rule_is_not_reset_by_authentication_success(
    streak_manager, notifier, store
):
    streak_manager.record_event("pdf_processing_failure", 100)

    streak_manager.record_success("authentication_failure", 110)

    streak_manager.record_event("pdf_processing_failure", 200)
    streak_manager.record_event("pdf_processing_failure", 300)

    process_pending(streak_manager, 300)

    assert notifier.send_alert.call_count == 1
    assert store.get_events("pdf_processing_failure") == [100, 200, 300]


def test_consecutive_failure_outside_time_window_is_not_counted(
    streak_manager, notifier
):
    for timestamp in (10, 20, 30, 40):
        streak_manager.record_event("authentication_failure", timestamp)

    # First four failures have aged out of the 5-minute detection window.
    streak_manager.record_event("authentication_failure", 400)

    assert notifier.send_alert.call_count == 0


def test_unconfirmed_security_incident_is_ignored(
    streak_manager, notifier, store
):
    streak_manager.record_event(
        "security_isolation_incident",
        timestamp=500,
        metadata={"confirmed": False},
    )

    assert store.get_events("security_isolation_incident") == []
    assert store.get_alert("security_isolation_incident") is None
    assert notifier.send_alert.call_count == 0


def test_security_incident_without_confirmation_metadata_is_ignored(
    streak_manager, notifier, store
):
    streak_manager.record_event(
        "security_isolation_incident",
        timestamp=500,
    )

    assert store.get_events("security_isolation_incident") == []
    assert store.get_alert("security_isolation_incident") is None
    assert notifier.send_alert.call_count == 0


def test_confirmed_security_incident_activates_immediate_alert(
    streak_manager, notifier, store
):
    streak_manager.record_event(
        "security_isolation_incident",
        timestamp=500,
        metadata={"confirmed": True, "source": "manual_review"},
    )

    process_pending(streak_manager, 500)

    alert = store.get_alert("security_isolation_incident")

    assert alert["status"] == "active"
    assert alert["severity"] == "SEV-1"
    assert notifier.send_alert.call_count == 1


def test_confirmed_security_metadata_is_not_sent_to_notifier(
    streak_manager, notifier
):
    sensitive_marker = "PRIVATE-CUSTOMER-DOCUMENT-CONTENT"

    streak_manager.record_event(
        "security_isolation_incident",
        timestamp=500,
        metadata={
            "confirmed": True,
            "evidence": sensitive_marker,
            "document_text": sensitive_marker,
        },
    )

    process_pending(streak_manager, 500)

    notifier_arguments = str(notifier.send_alert.call_args)

    assert sensitive_marker not in notifier_arguments
    assert "document_text" not in notifier_arguments


def test_non_finite_detection_window_is_rejected(
    notifier, store, clock
):
    manager = AlertManager(
        notifier=notifier,
        store=store,
        clock=clock,
        rules={
            "bad_window_event": {
                "threshold": 1,
                "window_seconds": float("inf"),
                "severity": "SEV-2",
            }
        },
    )

    manager.record_event("bad_window_event", timestamp=500)

    assert store.get_events("bad_window_event") == []
    assert store.get_alert("bad_window_event") is None
    assert notifier.send_alert.call_count == 0
