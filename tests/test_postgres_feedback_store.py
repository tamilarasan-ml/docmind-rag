import pytest

from postgres_feedback_store import PostgresFeedbackStore
from unittest.mock import MagicMock, patch


def test_requires_feedback_database_url(monkeypatch):
    monkeypatch.delenv("DOCMIND_FEEDBACK_DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError):
        PostgresFeedbackStore()


def test_rejects_empty_feedback_database_url(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_DATABASE_URL", " ")

    with pytest.raises(ValueError):
        PostgresFeedbackStore()


def test_uses_dedicated_feedback_database_url(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )
    monkeypatch.setenv(
        "DOCMIND_ALERT_DATABASE_URL",
        "postgresql://alerts-must-not-be-used",
    )

    from unittest.mock import patch

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

    assert pool_mock.call_args.kwargs["conninfo"] == (
        "postgresql://feedback-test"
    )
    assert pool_mock.call_args.kwargs["open"] is True
    assert pool_mock.call_args.kwargs["kwargs"]["row_factory"] is not None

    store.close()
    pool_mock.return_value.close.assert_called_once()


def test_does_not_initialize_schema_automatically(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    from unittest.mock import patch

    with patch("postgres_feedback_store.ConnectionPool"):
        store = PostgresFeedbackStore()

    assert not hasattr(store, "initialize_schema")

    store.close()

@pytest.mark.parametrize(
    "min_size",
    [0, -1, True, 1.5, "1"],
)
def test_rejects_invalid_min_size(min_size, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with pytest.raises(ValueError, match="min_size"):
        PostgresFeedbackStore(min_size=min_size)


@pytest.mark.parametrize(
    "max_size",
    [0, -1, True, 1.5, "5"],
)
def test_rejects_invalid_max_size(max_size, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with pytest.raises(ValueError, match="max_size"):
        PostgresFeedbackStore(min_size=1, max_size=max_size)


def test_rejects_max_size_smaller_than_min_size(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with pytest.raises(ValueError, match="max_size"):
        PostgresFeedbackStore(min_size=3, max_size=2)


@pytest.mark.parametrize(
    "timeout",
    [0, -1, True, "10", None],
)
def test_rejects_invalid_pool_timeout(timeout, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with pytest.raises(ValueError, match="timeout"):
        PostgresFeedbackStore(timeout=timeout)

@pytest.mark.parametrize(
    "timeout",
    [float("nan"), float("inf"), float("-inf")],
)
def test_rejects_non_finite_pool_timeout(timeout, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with pytest.raises(ValueError, match="timeout"):
        PostgresFeedbackStore(timeout=timeout)

VALID_FEEDBACK = {
    "user_id": "a" * 64,
    "provider": "google",
    "category": "bug",
    "rating": 2,
    "comments": "PDF upload failed.",
}

def test_submit_feedback_executes_parameterized_insert(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    expected_record = {
        "feedback_id": 1,
        **VALID_FEEDBACK,
        "status": "new",
    }

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        connection = pool_mock.return_value.connection.return_value
        cursor = connection.__enter__.return_value.cursor.return_value
        cursor.__enter__.return_value.fetchone.return_value = expected_record

        result = store.submit_feedback(VALID_FEEDBACK)

        cursor_instance = cursor.__enter__.return_value
        sql, parameters = cursor_instance.execute.call_args.args

        assert "INSERT INTO docmind_feedback.feedback_submissions" in sql
        assert "VALUES (%s, %s, %s, %s, %s)" in sql
        assert parameters == (
            VALID_FEEDBACK["user_id"],
            VALID_FEEDBACK["provider"],
            VALID_FEEDBACK["category"],
            VALID_FEEDBACK["rating"],
            VALID_FEEDBACK["comments"],
        )
        assert result == expected_record

        store.close()

@pytest.mark.parametrize(
    "feedback",
    [
        None,
        {},
        {"user_id": "a" * 64},
        "invalid-feedback",
    ],
)
def test_submit_feedback_rejects_invalid_payload(feedback, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        with pytest.raises(ValueError, match="Invalid feedback"):
            store.submit_feedback(feedback)

        pool_mock.return_value.connection.assert_not_called()
        store.close()

def test_list_feedback_without_status_filter(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    expected_records = [{"feedback_id": 1}, {"feedback_id": 2}]

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        connection = pool_mock.return_value.connection.return_value
        cursor_context = connection.__enter__.return_value.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        cursor.fetchall.return_value = expected_records

        result = store.list_feedback(limit=20, offset=5)

        sql, parameters = cursor.execute.call_args.args

        assert "FROM docmind_feedback.feedback_submissions" in sql
        assert "ORDER BY created_at DESC" in sql
        assert "LIMIT %s OFFSET %s" in sql
        assert "WHERE status = %s" not in sql
        assert parameters == (20, 5)
        assert result == expected_records

        store.close()

def test_list_feedback_with_status_filter(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    expected_records = [{"feedback_id": 3, "status": "new"}]

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        connection = pool_mock.return_value.connection.return_value
        cursor_context = connection.__enter__.return_value.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        cursor.fetchall.return_value = expected_records

        result = store.list_feedback(
            status="new",
            limit=10,
            offset=0,
        )

        sql, parameters = cursor.execute.call_args.args

        assert "WHERE status = %s" in sql
        assert "ORDER BY created_at DESC" in sql
        assert parameters == ("new", 10, 0)
        assert result == expected_records

        store.close()

@pytest.mark.parametrize(
    "status",
    ["invalid", "NEW", "", 123],
)
def test_list_feedback_rejects_invalid_status(status, monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        with pytest.raises(ValueError, match="status"):
            store.list_feedback(status=status)

        pool_mock.return_value.connection.assert_not_called()
        store.close()

@pytest.mark.parametrize(
    ("limit", "offset"),
    [
        (0, 0),
        (501, 0),
        (True, 0),
        (1.5, 0),
        (10, -1),
        (10, True),
        (10, 1.5),
    ],
)
def test_list_feedback_rejects_invalid_pagination(
    limit,
    offset,
    monkeypatch,
):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        with pytest.raises(ValueError):
            store.list_feedback(limit=limit, offset=offset)

        pool_mock.return_value.connection.assert_not_called()
        store.close()

@pytest.mark.parametrize(
    "status",
    ["new", "under_review", "resolved", "closed"],
)
def test_update_feedback_status_executes_parameterized_update(
    status,
    monkeypatch,
):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    expected_record = {
        "feedback_id": 42,
        "user_id": "a" * 64,
        "status": status,
    }

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        connection = pool_mock.return_value.connection.return_value
        cursor_context = connection.__enter__.return_value.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        cursor.fetchone.return_value = expected_record

        result = store.update_feedback_status(42, status)

        sql, parameters = cursor.execute.call_args.args

        assert "UPDATE docmind_feedback.feedback_submissions" in sql
        assert "SET status = %s" in sql
        assert "updated_at = CURRENT_TIMESTAMP" in sql
        assert "WHERE feedback_id = %s" in sql
        assert parameters == (status, 42)
        assert result == expected_record

        store.close()

@pytest.mark.parametrize(
    "status",
    ["invalid", "NEW", "", None, 123],
)
def test_update_feedback_status_rejects_invalid_status(
    status,
    monkeypatch,
):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        with pytest.raises(ValueError, match="status"):
            store.update_feedback_status(42, status)

        pool_mock.return_value.connection.assert_not_called()
        store.close()

def test_update_feedback_status_returns_none_for_missing_feedback(
    monkeypatch,
):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_DATABASE_URL",
        "postgresql://feedback-test",
    )

    with patch("postgres_feedback_store.ConnectionPool") as pool_mock:
        store = PostgresFeedbackStore()

        connection = pool_mock.return_value.connection.return_value
        cursor_context = connection.__enter__.return_value.cursor.return_value
        cursor = cursor_context.__enter__.return_value
        cursor.fetchone.return_value = None

        result = store.update_feedback_status(999, "resolved")

        assert result is None

        store.close()