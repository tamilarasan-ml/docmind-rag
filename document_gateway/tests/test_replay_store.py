import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import replay_store
from replay_store import (
    ReplayStoreConfigurationError,
    consume_assertion,
)


class FakeCursor:
    def __init__(self, returned_row):
        self.returned_row = returned_row
        self.executed_queries = []
        self.params = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params=None):
        self.executed_queries.append(query)
        self.params.append(params)

    def fetchone(self):
        return self.returned_row


class FakeConnection:
    def __init__(self, cursor):
        self.fake_cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def cursor(self):
        return self.fake_cursor


def test_replay_store_requires_database_configuration(monkeypatch):
    monkeypatch.delenv("DOCMIND_DOCUMENT_DATABASE_URL", raising=False)

    with pytest.raises(ReplayStoreConfigurationError):
        consume_assertion(
            jti="assertion-001",
            user_id="user-001",
            expires_at=1800000000,
        )


@pytest.mark.parametrize(
    ("returned_row", "expected"),
    [
        (("assertion-001",), True),
        (None, False),
    ],
)
def test_replay_store_returns_first_use_result(
    monkeypatch,
    returned_row,
    expected,
):
    monkeypatch.setenv(
        "DOCMIND_DOCUMENT_DATABASE_URL",
        "postgresql://test:test@localhost/testdb",
    )

    cursor = FakeCursor(returned_row)
    connection = FakeConnection(cursor)

    connect = Mock(return_value=connection)
    monkeypatch.setattr(replay_store.psycopg, "connect", connect)

    result = consume_assertion(
        jti="assertion-001",
        user_id="user-001",
        expires_at=1800000000,
    )

    assert result is expected
    connect.assert_called_once()

    assert len(cursor.executed_queries) == 2

    assert "DELETE FROM docmind_documents.identity_assertion_replays" in (
        cursor.executed_queries[0]
    )

    assert "ON CONFLICT (jti) DO NOTHING" in cursor.executed_queries[1]
    assert "RETURNING jti" in cursor.executed_queries[1]

    assert cursor.params[1] == (
        "assertion-001",
        "user-001",
        1800000000,
    )


def test_replay_store_propagates_database_failure(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_DOCUMENT_DATABASE_URL",
        "postgresql://test:test@localhost/testdb",
    )

    monkeypatch.setattr(
        replay_store.psycopg,
        "connect",
        Mock(side_effect=RuntimeError("Database unavailable")),
    )

    with pytest.raises(RuntimeError, match="Database unavailable"):
        consume_assertion(
            jti="assertion-001",
            user_id="user-001",
            expires_at=1800000000,
        )