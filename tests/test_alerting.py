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


def test_alert_is_not_sent_before_threshold(manager, notifier):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)

    assert notifier.send_alert.call_count == 0


def test_alert_is_sent_when_threshold_is_reached(manager, notifier):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)
    manager.record_event("pdf_processing_failure", timestamp=300)

    assert notifier.send_alert.call_count == 1


def test_events_outside_sliding_window_are_not_counted(manager, notifier):
    manager.record_event("pdf_processing_failure", timestamp=100)
    manager.record_event("pdf_processing_failure", timestamp=200)
    manager.record_event("pdf_processing_failure", timestamp=800)

    assert notifier.send_alert.call_count == 0


def test_duplicate_alert_is_suppressed(manager, notifier):
    for timestamp in (100, 200, 300, 400, 500, 600):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

    assert notifier.send_alert.call_count == 1


def test_recovery_notification_is_sent_after_alert_clears(
    manager, notifier
):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

    clock.return_value = 1000
    manager.evaluate_recovery(
        "pdf_processing_failure",
        timestamp=1000,
    )

    assert notifier.send_alert.call_count == 1
    assert notifier.send_recovery.call_count == 1


def test_notification_failure_does_not_interrupt_application(
    manager, notifier
):
    notifier.send_alert.side_effect = RuntimeError("SMTP unavailable")

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp=timestamp)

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

    alert_message = str(notifier.send_alert.call_args)

    assert sensitive_text not in alert_message
    assert "document_text" not in alert_message


def test_alert_state_is_persisted(manager, store):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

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

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "active"
    assert alert["notification_status"] == "failed"
    assert alert["notification_attempts"] == 1


def test_recovery_state_is_persisted(manager, notifier, store):
    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

    clock.return_value = 1000
    manager.evaluate_recovery(
        "pdf_processing_failure",
        timestamp=1000,
    )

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
    clock.return_value = 310

    for timestamp in (100, 200, 300):
        manager.record_event("pdf_processing_failure", timestamp)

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
