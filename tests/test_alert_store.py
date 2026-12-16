
import pytest

from alert_store import AlertStore


@pytest.fixture
def store(tmp_path):
    return AlertStore(str(tmp_path / "alerts.db"))


def test_initializes_database(store):
    assert store is not None


def test_records_and_retrieves_event(store):
    store.record_event("pdf_processing_failure", 100)
    assert store.get_events("pdf_processing_failure") == [100]


def test_records_multiple_events(store):
    for timestamp in (100, 200, 300):
        store.record_event("pdf_processing_failure", timestamp)

    assert store.get_events("pdf_processing_failure") == [
        100, 200, 300
    ]


def test_events_survive_store_reinitialization(tmp_path):
    db_path = str(tmp_path / "alerts.db")

    first_store = AlertStore(db_path)
    first_store.record_event("pdf_processing_failure", 100)
    first_store.close()

    second_store = AlertStore(db_path)

    assert second_store.get_events("pdf_processing_failure") == [100]
    second_store.close()


def test_event_types_are_isolated(store):
    store.record_event("pdf_processing_failure", 100)
    store.record_event("ai_response_failure", 200)

    assert store.get_events("pdf_processing_failure") == [100]
    assert store.get_events("ai_response_failure") == [200]


def test_prunes_events_outside_window(store):
    for timestamp in (100, 200, 300):
        store.record_event("pdf_processing_failure", timestamp)

    store.prune_events("pdf_processing_failure", 850, 600)

    assert store.get_events("pdf_processing_failure") == [300]


def test_rejects_invalid_event_type(store):
    with pytest.raises(ValueError):
        store.record_event("", 100)


def test_rejects_invalid_timestamp(store):
    with pytest.raises(ValueError):
        store.record_event("pdf_processing_failure", float("nan"))


def test_creates_persistent_active_alert(store):
    created = store.activate_alert(
        "pdf_processing_failure", "SEV-2", 100
    )

    assert created is True

    alert = store.get_alert("pdf_processing_failure")
    assert alert["status"] == "active"
    assert alert["severity"] == "SEV-2"
    assert alert["notification_status"] == "pending"


def test_duplicate_active_alert_is_suppressed(store):
    assert store.activate_alert(
        "pdf_processing_failure", "SEV-2", 100
    ) is True

    assert store.activate_alert(
        "pdf_processing_failure", "SEV-2", 200
    ) is False


def test_active_alert_survives_reinitialization(tmp_path):
    db_path = str(tmp_path / "alerts.db")

    first = AlertStore(db_path)
    first.activate_alert("pdf_processing_failure", "SEV-2", 100)
    first.close()

    second = AlertStore(db_path)

    alert = second.get_alert("pdf_processing_failure")
    assert alert["status"] == "active"
    second.close()


def test_records_notification_attempt(store):
    store.activate_alert("pdf_processing_failure", "SEV-2", 100)

    result = store.record_notification_attempt(
        "pdf_processing_failure", 110, "sent"
    )

    alert = store.get_alert("pdf_processing_failure")

    assert result is True
    assert alert["notification_attempts"] == 1
    assert alert["notification_status"] == "sent"
    assert alert["last_notification_attempt"] == 110


def test_failed_notification_remains_retryable(store):
    store.activate_alert("pdf_processing_failure", "SEV-2", 100)

    store.record_notification_attempt(
        "pdf_processing_failure", 110, "failed"
    )

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "active"
    assert alert["notification_status"] == "failed"


def test_marks_alert_recovered(store):
    store.activate_alert("pdf_processing_failure", "SEV-2", 100)

    assert store.mark_recovered("pdf_processing_failure", 200) is True

    alert = store.get_alert("pdf_processing_failure")

    assert alert["status"] == "recovered"
    assert alert["recovered_at"] == 200


def test_recovered_alert_can_be_activated_again(store):
    store.activate_alert("pdf_processing_failure", "SEV-2", 100)
    store.mark_recovered("pdf_processing_failure", 200)

    assert store.activate_alert(
        "pdf_processing_failure", "SEV-2", 300
    ) is True

    alert = store.get_alert("pdf_processing_failure")
    assert alert["status"] == "active"
    assert alert["created_at"] == 300
    assert alert["notification_attempts"] == 0


def test_rejects_invalid_notification_status(store):
    store.activate_alert("pdf_processing_failure", "SEV-2", 100)

    with pytest.raises(ValueError):
        store.record_notification_attempt(
            "pdf_processing_failure", 110, "unknown"
        )


def test_rejects_negative_window(store):
    with pytest.raises(ValueError):
        store.prune_events("pdf_processing_failure", 100, -1)


def test_cleanup_retains_current_streak_and_deletes_old_pre_reset_events(store):
    event = "retention_consecutive_failure"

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

    assert result["events_deleted"] == 2
    assert store.get_events(event) == [130]
    assert store.get_events_since_reset(event) == [130]


def test_cleanup_does_not_delete_events_without_reset_boundary(store):
    event = "retention_without_reset"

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

def test_cleanup_respects_event_batch_size(store):
    event = "retention_batch_limit"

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