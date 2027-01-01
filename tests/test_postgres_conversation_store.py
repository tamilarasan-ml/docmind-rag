
from unittest.mock import MagicMock, patch

import pytest

from postgres_conversation_store import PostgresConversationStore


VALID_DATABASE_URL = "postgresql://test:test@localhost:5432/docmind_test"


class TestPostgresConversationStoreInitialization:

    def test_initializes_with_explicit_database_url(self):
        with patch(
            "postgres_document_store.ConnectionPool"
        ):
            pass

        with patch(
            "postgres_conversation_store.ConnectionPool"
        ) as pool_mock:
            store = PostgresConversationStore(
                database_url=VALID_DATABASE_URL
            )

            pool_mock.assert_called_once()

            call_args = pool_mock.call_args.kwargs
            assert call_args["conninfo"] == VALID_DATABASE_URL
            assert call_args["min_size"] == 1
            assert call_args["max_size"] == 5
            assert call_args["timeout"] == 10
            assert call_args["kwargs"]["row_factory"] is not None
            assert call_args["open"] is True
            assert store.pool is pool_mock.return_value

    def test_uses_dedicated_environment_variable(self, monkeypatch):
        monkeypatch.setenv(
            "DOCMIND_DOCUMENT_DATABASE_URL",
            VALID_DATABASE_URL,
        )
        monkeypatch.setenv(
            "DOCMIND_FEEDBACK_DATABASE_URL",
            "postgresql://wrong:wrong@localhost:5432/feedback",
        )

        with patch(
            "postgres_conversation_store.ConnectionPool"
        ) as pool_mock:
            PostgresConversationStore()

            assert (
                pool_mock.call_args.kwargs["conninfo"]
                == VALID_DATABASE_URL
            )

    def test_rejects_missing_database_url(self, monkeypatch):
        monkeypatch.delenv(
            "DOCMIND_DOCUMENT_DATABASE_URL",
            raising=False,
        )

        with pytest.raises(
            ValueError,
            match="DOCMIND_DOCUMENT_DATABASE_URL",
        ):
            PostgresConversationStore()

    @pytest.mark.parametrize(
        "database_url",
        [
            "mysql://localhost/database",
            "https://example.com/database",
        ],
    )
    def test_rejects_invalid_database_url(self, database_url):
        with pytest.raises(ValueError, match="PostgreSQL"):
            PostgresConversationStore(database_url=database_url)

    @pytest.mark.parametrize(
        "min_size,max_size,timeout",
        [
            (0, 5, 10),
            (-1, 5, 10),
            (True, 5, 10),
            (3, 2, 10),
            (1, 5, 0),
            (1, 5, -1),
            (1, 5, True),
        ],
    )
    def test_rejects_invalid_pool_configuration(
        self,
        min_size,
        max_size,
        timeout,
    ):
        with pytest.raises(ValueError):
            PostgresConversationStore(
                database_url=VALID_DATABASE_URL,
                min_size=min_size,
                max_size=max_size,
                timeout=timeout,
            )


class TestGetOrCreateConversation:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_conversation_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresConversationStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_connection = (
            pool_mock.return_value.connection.return_value
        )
        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def test_creates_and_returns_owner_conversation(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        document_id = "document-123"
        owner_user_id = "test-user"

        expected_conversation = {
            "conversation_id": "conversation-123",
            "document_id": document_id,
            "owner_user_id": owner_user_id,
        }

        cursor.fetchone.side_effect = [
            {"document_id": document_id},
            expected_conversation,
        ]

        try:
            result = store.get_or_create_conversation(
                document_id,
                owner_user_id,
            )

            assert result == expected_conversation
            assert cursor.execute.call_count == 3

            first_query = cursor.execute.call_args_list[0]
            assert "%s" in first_query.args[0]
            assert "FOR UPDATE" in first_query.args[0]
            assert first_query.args[1] == (
                document_id,
                owner_user_id,
            )

            insert_call = cursor.execute.call_args_list[1]
            assert "ON CONFLICT (document_id) DO NOTHING" in (
                insert_call.args[0]
            )
            assert insert_call.args[1][1:] == (
                document_id,
                owner_user_id,
            )

            final_query = cursor.execute.call_args_list[2]
            assert final_query.args[1] == (
                document_id,
                owner_user_id,
            )
        finally:
            store.close()
            pool_patch.stop()

    def test_returns_none_for_document_not_owned_by_user(self):
        pool_patch, store, cursor = self._create_store_with_cursor()
        cursor.fetchone.return_value = None

        try:
            result = store.get_or_create_conversation(
                "document-123",
                "different-user",
            )

            assert result is None
            assert cursor.execute.call_count == 1
        finally:
            store.close()
            pool_patch.stop()

    @pytest.mark.parametrize(
        "document_id,owner_user_id",
        [
            ("", "test-user"),
            ("document-123", ""),
            ("document-123", None),
        ],
    )
    def test_rejects_missing_identifiers(
        self,
        document_id,
        owner_user_id,
    ):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(ValueError):
                store.get_or_create_conversation(
                    document_id,
                    owner_user_id,
                )

            cursor.execute.assert_not_called()
        finally:
            store.close()
            pool_patch.stop()


class TestAddMessage:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_conversation_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresConversationStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_connection = (
            pool_mock.return_value.connection.return_value
        )
        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def test_saves_user_message_for_ready_document(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        conversation_id = "conversation-123"
        owner_user_id = "test-user"

        expected_message = {
            "message_id": "message-123",
            "conversation_id": conversation_id,
            "owner_user_id": owner_user_id,
            "role": "user",
            "content": "Summarize this document.",
            "citations": [],
        }

        cursor.fetchone.side_effect = [
            {"conversation_id": conversation_id},
            expected_message,
        ]

        try:
            result = store.add_message(
                conversation_id=conversation_id,
                owner_user_id=owner_user_id,
                role="user",
                content="Summarize this document.",
            )

            assert result == expected_message
            assert cursor.execute.call_count == 3

            verify_call = cursor.execute.call_args_list[0]
            assert "d.status = 'ready'" in verify_call.args[0]
            assert "FOR UPDATE" in verify_call.args[0]
            assert verify_call.args[1] == (
                conversation_id,
                owner_user_id,
            )

            insert_call = cursor.execute.call_args_list[1]
            assert insert_call.args[1][1:5] == (
                conversation_id,
                owner_user_id,
                "user",
                "Summarize this document.",
            )

            update_call = cursor.execute.call_args_list[2]
            assert "updated_at = CURRENT_TIMESTAMP" in (
                update_call.args[0]
            )
        finally:
            store.close()
            pool_patch.stop()

    def test_saves_assistant_message_with_citations(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        citations = [
            {"page": 2, "chunk_id": "chunk_1"},
        ]

        cursor.fetchone.side_effect = [
            {"conversation_id": "conversation-123"},
            {"message_id": "message-456"},
        ]

        try:
            store.add_message(
                conversation_id="conversation-123",
                owner_user_id="test-user",
                role="assistant",
                content="The document describes payment processing.",
                citations=citations,
            )

            insert_call = cursor.execute.call_args_list[1]
            parameters = insert_call.args[1]

            assert parameters[3] == "assistant"
            assert parameters[4] == (
                "The document describes payment processing."
            )
            assert parameters[5].obj == citations
        finally:
            store.close()
            pool_patch.stop()

    def test_uses_empty_citations_by_default(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        cursor.fetchone.side_effect = [
            {"conversation_id": "conversation-123"},
            {"message_id": "message-123"},
        ]

        try:
            store.add_message(
                conversation_id="conversation-123",
                owner_user_id="test-user",
                role="user",
                content="Hello",
            )

            insert_call = cursor.execute.call_args_list[1]
            assert insert_call.args[1][5].obj == []
        finally:
            store.close()
            pool_patch.stop()

    @pytest.mark.parametrize(
        "role,content,citations",
        [
            ("system", "Hello", []),
            ("user", "", []),
            ("assistant", "   ", []),
            ("user", "Hello", {}),
            ("user", "Hello", "invalid"),
        ],
    )
    def test_rejects_invalid_message_input(
        self,
        role,
        content,
        citations,
    ):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(ValueError):
                store.add_message(
                    conversation_id="conversation-123",
                    owner_user_id="test-user",
                    role=role,
                    content=content,
                    citations=citations,
                )

            cursor.execute.assert_not_called()
        finally:
            store.close()
            pool_patch.stop()

    def test_returns_none_for_unowned_or_non_ready_conversation(self):
        pool_patch, store, cursor = self._create_store_with_cursor()
        cursor.fetchone.return_value = None

        try:
            result = store.add_message(
                conversation_id="conversation-123",
                owner_user_id="different-user",
                role="user",
                content="Hello",
            )

            assert result is None
            assert cursor.execute.call_count == 1
        finally:
            store.close()
            pool_patch.stop()


class TestGetMessages:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_conversation_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresConversationStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_connection = (
            pool_mock.return_value.connection.return_value
        )
        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def test_retrieves_messages_for_ready_document_in_chronological_order(
        self,
    ):
        pool_patch, store, cursor = self._create_store_with_cursor()

        expected_messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ]
        cursor.fetchall.return_value = expected_messages

        try:
            result = store.get_messages(
                conversation_id="conversation-123",
                owner_user_id="test-user",
            )

            assert result == expected_messages

            query_call = cursor.execute.call_args
            query = query_call.args[0]

            assert "m.owner_user_id = %s" in query
            assert "d.status = 'ready'" in query
            assert "ORDER BY m.created_at ASC, m.message_id ASC" in (
                query
            )
            assert query_call.args[1] == (
                "conversation-123",
                "test-user",
            )
        finally:
            store.close()
            pool_patch.stop()

    def test_returns_empty_list_when_no_messages_exist(self):
        pool_patch, store, cursor = self._create_store_with_cursor()
        cursor.fetchall.return_value = []

        try:
            result = store.get_messages(
                "conversation-123",
                "test-user",
            )

            assert result == []
        finally:
            store.close()
            pool_patch.stop()

    def test_rejects_missing_identifiers(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(ValueError):
                store.get_messages("", "test-user")

            with pytest.raises(ValueError):
                store.get_messages(
                    "conversation-123",
                    "",
                )

            cursor.execute.assert_not_called()
        finally:
            store.close()
            pool_patch.stop()
