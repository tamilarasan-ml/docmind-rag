
import uuid
from unittest.mock import MagicMock, patch

import pytest
import struct

from postgres_document_store import PostgresDocumentStore


VALID_DATABASE_URL = "postgresql://test:test@localhost:5432/docmind_test"


class TestPostgresDocumentStoreInitialization:

    def test_initializes_with_explicit_database_url(self):
        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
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

        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            PostgresDocumentStore()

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
            PostgresDocumentStore()

    @pytest.mark.parametrize(
        "database_url",
        [
            "mysql://localhost/database",
            "https://example.com/database",
        ],
    )
    def test_rejects_invalid_database_url(self, database_url):
        with pytest.raises(ValueError, match="PostgreSQL"):
            PostgresDocumentStore(database_url=database_url)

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
        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            with pytest.raises(ValueError):
                PostgresDocumentStore(
                    database_url=VALID_DATABASE_URL,
                    min_size=min_size,
                    max_size=max_size,
                    timeout=timeout,
                )

            pool_mock.assert_not_called()

    def test_close_closes_pool(self):
        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
                database_url=VALID_DATABASE_URL
            )

            store.close()

            pool_mock.return_value.close.assert_called_once()
            assert store.pool is None


class TestCreateDocument:

    def test_creates_document_with_uploading_status(self):
        expected_document = {
            "document_id": uuid.uuid4(),
            "owner_user_id": "test-user",
            "filename": "sample.pdf",
            "status": "uploading",
        }

        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
                database_url=VALID_DATABASE_URL
            )

            connection = MagicMock()
            cursor = MagicMock()
            cursor.fetchone.return_value = expected_document

            pool_mock.return_value.connection.return_value.__enter__.return_value = (
                connection
            )
            connection.cursor.return_value.__enter__.return_value = cursor

            result = store.create_document(
                owner_user_id="test-user",
                filename="sample.pdf",
                sha256="a" * 64,
                blob_name="documents/test-document/original.pdf",
                size_bytes=1024,
            )

            assert result == expected_document

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "INSERT INTO docmind_documents.documents" in query
            assert "'uploading'" in query
            assert parameters[1] == "test-user"
            assert parameters[2] == "sample.pdf"
            assert parameters[3] == "a" * 64
            assert (
                parameters[4]
                == "documents/test-document/original.pdf"
            )
            assert parameters[6] == 1024
            assert isinstance(parameters[0], uuid.UUID)

    def test_preserves_supplied_document_id(self):
        supplied_id = uuid.uuid4()

        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
                database_url=VALID_DATABASE_URL
            )

            connection = MagicMock()
            cursor = MagicMock()
            cursor.fetchone.return_value = {
                "document_id": supplied_id,
                "owner_user_id": "test-user",
                "status": "uploading",
            }

            pool_mock.return_value.connection.return_value.__enter__.return_value = (
                connection
            )
            connection.cursor.return_value.__enter__.return_value = cursor

            result = store.create_document(
                owner_user_id="test-user",
                filename="sample.pdf",
                sha256="a" * 64,
                blob_name=f"documents/{supplied_id}.pdf",
                size_bytes=1024,
                document_id=supplied_id,
            )

            parameters = cursor.execute.call_args.args[1]

            assert result["document_id"] == supplied_id
            assert parameters[0] == supplied_id

    @pytest.mark.parametrize(
        "overrides",
        [
            {"owner_user_id": ""},
            {"filename": ""},
            {"sha256": "invalid"},
            {"blob_name": ""},
            {"size_bytes": 0},
            {"size_bytes": True},
            {"mime_type": "text/plain"},
        ],
    )
    def test_rejects_invalid_document_data(self, overrides):
        values = {
            "owner_user_id": "test-user",
            "filename": "sample.pdf",
            "sha256": "a" * 64,
            "blob_name": "documents/test-document/original.pdf",
            "size_bytes": 1024,
            "mime_type": "application/pdf",
        }
        values.update(overrides)

        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
                database_url=VALID_DATABASE_URL
            )

            with pytest.raises(ValueError):
                store.create_document(**values)

            pool_mock.return_value.connection.assert_not_called()


class TestUpdateDocumentStatus:

    def _create_store_with_cursor(
        self,
        current_status,
        result_status="processing",
    ):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_mock.return_value.connection.return_value.__enter__.return_value = (
            connection
        )
        connection.cursor.return_value.__enter__.return_value = cursor

        cursor.fetchone.side_effect = [
            {"status": current_status},
            {
                "document_id": uuid.uuid4(),
                "owner_user_id": "test-user",
                "status": result_status,
            },
        ]

        return pool_patch, store, cursor

    @pytest.mark.parametrize(
    ("current_status", "new_status"),
    [
        ("uploading", "processing"),
        ("uploading", "failed"),
        ("uploading", "deleting"),
        ("processing", "ready"),
        ("processing", "failed"),
        ("processing", "deleting"),
        ("ready", "deleting"),
        ("failed", "processing"),
        ("failed", "deleting"),
        ("deleting", "deleted"),
    ],
)
    def test_allows_permitted_lifecycle_transitions(
        self,
        current_status,
        new_status,
    ):
        pool_patch, store, cursor = self._create_store_with_cursor(
            current_status,
            result_status=new_status,
        )

        try:
            result = store.update_document_status(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
                new_status=new_status,
            )

            assert result["status"] == new_status
            assert cursor.execute.call_count == 2

            update_parameters = cursor.execute.call_args.args[1]

            assert update_parameters[0] == new_status
            assert update_parameters[1] == new_status
            assert update_parameters[3] == "test-user"

        finally:
            pool_patch.stop()

    @pytest.mark.parametrize(
    ("current_status", "new_status"),
    [
        ("uploading", "ready"),
        ("processing", "uploading"),
        ("ready", "processing"),
        ("ready", "failed"),
        ("failed", "ready"),
        ("deleting", "ready"),
        ("deleted", "uploading"),
        ("deleted", "processing"),
        ("deleted", "deleting"),
    ],
)
    def test_rejects_prohibited_lifecycle_transitions(
        self,
        current_status,
        new_status,
    ):
        pool_patch, store, cursor = self._create_store_with_cursor(
            current_status,
        )

        try:
            with pytest.raises(
                ValueError,
                match="Invalid document status transition",
            ):
                store.update_document_status(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    new_status=new_status,
                )

            # Only the SELECT should execute; UPDATE must not run.
            assert cursor.execute.call_count == 1

        finally:
            pool_patch.stop()

    def test_allows_uploading_to_processing(self):
        pool_patch, store, cursor = (
            self._create_store_with_cursor("uploading")
        )

        try:
            result = store.update_document_status(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
                new_status="processing",
            )

            assert result["status"] == "processing"

            update_parameters = cursor.execute.call_args.args[1]

            assert update_parameters[0] == "processing"
            assert update_parameters[1] == "processing"
            assert update_parameters[3] == "test-user"

            assert cursor.execute.call_count == 2

        finally:
            pool_patch.stop()

    def test_rejects_invalid_transition(self):
        pool_patch, store, cursor = (
            self._create_store_with_cursor("ready")
        )

        try:
            with pytest.raises(
                ValueError,
                match="Invalid document status transition",
            ):
                store.update_document_status(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    new_status="processing",
                )

            assert cursor.execute.call_count == 1

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_not_owned_by_user(self):
        pool_patch, store, cursor = (
            self._create_store_with_cursor(None)
        )

        try:
            cursor.fetchone.side_effect = None
            cursor.fetchone.return_value = None

            result = store.update_document_status(
                document_id=uuid.uuid4(),
                owner_user_id="another-user",
                new_status="processing",
            )

            assert result is None
            assert cursor.execute.call_count == 1

        finally:
            pool_patch.stop()

    def test_rejects_unknown_status(self):
        pool_patch, store, cursor = (
            self._create_store_with_cursor("uploading")
        )

        try:
            with pytest.raises(
                ValueError,
                match="Invalid document status",
            ):
                store.update_document_status(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    new_status="unknown",
                )

            assert cursor.execute.call_count == 0

        finally:
            pool_patch.stop()

class TestListDocuments:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_mock.return_value.connection.return_value.__enter__.return_value = (
            connection
        )
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def test_lists_only_current_users_non_deleted_documents(self):
        expected_documents = [
            {
                "document_id": uuid.uuid4(),
                "owner_user_id": "test-user",
                "filename": "latest.pdf",
                "status": "ready",
            },
            {
                "document_id": uuid.uuid4(),
                "owner_user_id": "test-user",
                "filename": "older.pdf",
                "status": "processing",
            },
        ]

        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchall.return_value = expected_documents

            result = store.list_documents(
                owner_user_id="test-user"
            )

            assert result == expected_documents

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "WHERE owner_user_id = %s" in query
            assert "status <> 'deleted'" in query
            assert "ORDER BY created_at DESC" in query
            assert parameters == ("test-user",)

        finally:
            pool_patch.stop()

    def test_filters_documents_by_status(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchall.return_value = []

            result = store.list_documents(
                owner_user_id="test-user",
                status="ready",
            )

            assert result == []

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "owner_user_id = %s" in query
            assert "status <> 'deleted'" in query
            assert "AND status = %s" in query
            assert parameters == ("test-user", "ready")

        finally:
            pool_patch.stop()

    def test_returns_empty_list_when_user_has_no_documents(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchall.return_value = []

            result = store.list_documents(
                owner_user_id="test-user"
            )

            assert result == []

        finally:
            pool_patch.stop()

    def test_rejects_missing_owner_user_id(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(
                ValueError,
                match="owner_user_id is required",
            ):
                store.list_documents(owner_user_id="")

            cursor.execute.assert_not_called()

        finally:
            pool_patch.stop()

    def test_rejects_unknown_status(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(
                ValueError,
                match="Invalid document status",
            ):
                store.list_documents(
                    owner_user_id="test-user",
                    status="unknown",
                )

            cursor.execute.assert_not_called()

        finally:
            pool_patch.stop()

    def test_rejects_deleted_status_filter(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchall.return_value = []

            result = store.list_documents(
                owner_user_id="test-user",
                status="deleted",
            )

            assert result == []

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "status <> 'deleted'" in query
            assert "AND status = %s" in query
            assert parameters == ("test-user", "deleted")

        finally:
            pool_patch.stop()

class TestGetDocument:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_mock.return_value.connection.return_value.__enter__.return_value = (
            connection
        )
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def test_returns_document_owned_by_user(self):
        document_id = uuid.uuid4()

        expected_document = {
            "document_id": document_id,
            "owner_user_id": "test-user",
            "filename": "sample.pdf",
            "status": "ready",
        }

        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = expected_document

            result = store.get_document(
                document_id=document_id,
                owner_user_id="test-user",
            )

            assert result == expected_document

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "FROM docmind_documents.documents" in query
            assert "document_id = %s" in query
            assert "owner_user_id = %s" in query
            assert "status <> 'deleted'" in query
            assert parameters == (document_id, "test-user")

        finally:
            pool_patch.stop()

    def test_returns_none_for_nonexistent_document(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = None

            result = store.get_document(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
            )

            assert result is None

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_owned_by_another_user(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = None

            result = store.get_document(
                document_id=uuid.uuid4(),
                owner_user_id="another-user",
            )

            assert result is None

            query = cursor.execute.call_args.args[0]
            parameters = cursor.execute.call_args.args[1]

            assert "owner_user_id = %s" in query
            assert parameters[1] == "another-user"

        finally:
            pool_patch.stop()

    def test_excludes_deleted_documents(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = None

            result = store.get_document(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
            )

            assert result is None

            query = cursor.execute.call_args.args[0]

            assert "status <> 'deleted'" in query

        finally:
            pool_patch.stop()

    def test_allows_retrieval_of_deleting_document(self):
        document_id = uuid.uuid4()

        deleting_document = {
            "document_id": document_id,
            "owner_user_id": "test-user",
            "status": "deleting",
        }

        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = deleting_document

            result = store.get_document(
                document_id=document_id,
                owner_user_id="test-user",
            )

            assert result == deleting_document
            assert result["status"] == "deleting"

        finally:
            pool_patch.stop()

    def test_rejects_missing_owner_user_id(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            with pytest.raises(
                ValueError,
                match="owner_user_id is required",
            ):
                store.get_document(
                    document_id=uuid.uuid4(),
                    owner_user_id="",
                )

            cursor.execute.assert_not_called()

        finally:
            pool_patch.stop()

class TestSaveDocumentChunks:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_connection = pool_mock.return_value.connection.return_value

        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        cursor.fetchone.return_value = {"status": "processing"}

        return pool_patch, store, cursor, pool_connection

    def _valid_chunks(self):
        return [
            {
                "id": "chunk_0",
                "text": "First document chunk.",
                "page": 1,
                "embedding": [0.25] + [0.0] * 1535,
            },
            {
                "id": "chunk_1",
                "text": "Second document chunk.",
                "page": 2,
                "embedding": [0.5] + [0.0] * 1535,
            },
        ]

    def test_saves_chunks_and_updates_document_metadata(self):
        document_id = uuid.uuid4()

        pool_patch, store, cursor, _ = (
            self._create_store_with_cursor()
        )

        try:
            result = store.save_document_chunks(
                document_id=document_id,
                owner_user_id="test-user",
                chunks=self._valid_chunks(),
                embedding_model="text-embedding-3-small",
            )

            assert result == 2

            # Verify document ownership and processing status.
            first_query = cursor.execute.call_args_list[0].args[0]
            assert "FOR UPDATE" in first_query

            first_parameters = cursor.execute.call_args_list[0].args[1]
            assert first_parameters == (
                document_id,
                "test-user",
            )

            # Verify previous partial chunks are replaced.
            delete_query = cursor.execute.call_args_list[1].args[0]
            assert "DELETE FROM docmind_documents.document_chunks" in delete_query

            delete_parameters = cursor.execute.call_args_list[1].args[1]
            assert delete_parameters == (
                document_id,
                "test-user",
            )

            # Verify chunk insertion.
            cursor.executemany.assert_called_once()

            insert_query, rows = cursor.executemany.call_args.args

            assert "INSERT INTO docmind_documents.document_chunks" in insert_query
            assert len(rows) == 2

            assert rows[0][0] == document_id
            assert rows[0][1] == "test-user"
            assert rows[0][2] == "chunk_0"
            assert rows[0][3] == "First document chunk."
            assert rows[0][4] == 1
            assert rows[0][5] == 0

            assert rows[1][2] == "chunk_1"
            assert rows[1][4] == 2
            assert rows[1][5] == 1

            # Verify embedding metadata.
            assert len(rows[0][6]) == 1536 * 4
            assert rows[0][7] == 1536

            # Verify document metadata update.
            update_query = cursor.execute.call_args_list[2].args[0]
            update_parameters = cursor.execute.call_args_list[2].args[1]

            assert "UPDATE docmind_documents.documents" in update_query
            assert update_parameters == (
                2,
                "text-embedding-3-small",
                1536,
                "float32-le",
                document_id,
                "test-user",
            )

        finally:
            pool_patch.stop()

    def test_serializes_embedding_as_little_endian_float32(self):
        pool_patch, store, cursor, _ = (
            self._create_store_with_cursor()
        )

        try:
            store.save_document_chunks(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
                chunks=self._valid_chunks(),
                embedding_model="text-embedding-3-small",
            )

            _, rows = cursor.executemany.call_args.args

            embedding_bytes = rows[0][6]

            assert len(embedding_bytes) == 6144

            first_value = struct.unpack(
                "<f",
                embedding_bytes[:4],
            )[0]

            assert first_value == pytest.approx(0.25)

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_not_owned_by_user(self):
        pool_patch, store, cursor, _ = (
            self._create_store_with_cursor()
        )

        try:
            cursor.fetchone.return_value = None

            result = store.save_document_chunks(
                document_id=uuid.uuid4(),
                owner_user_id="another-user",
                chunks=self._valid_chunks(),
                embedding_model="text-embedding-3-small",
            )

            assert result is None
            cursor.executemany.assert_not_called()

            # No deletion or metadata update after ownership failure.
            assert cursor.execute.call_count == 1

        finally:
            pool_patch.stop()

    def test_rejects_document_not_in_processing_status(self):
        pool_patch, store, cursor, _ = (
            self._create_store_with_cursor()
        )

        try:
            cursor.fetchone.return_value = {"status": "ready"}

            with pytest.raises(
                ValueError,
                match="processing status",
            ):
                store.save_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    chunks=self._valid_chunks(),
                    embedding_model="text-embedding-3-small",
                )

            assert cursor.execute.call_count == 1
            cursor.executemany.assert_not_called()

        finally:
            pool_patch.stop()

    def test_rejects_invalid_embedding_dimensions_before_database_access(self):
        pool_patch, store, cursor, _ = (
            self._create_store_with_cursor()
        )

        try:
            chunks = self._valid_chunks()
            chunks[0]["embedding"] = [0.25] * 10

            with pytest.raises(
                ValueError,
                match="1536 values",
            ):
                store.save_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    chunks=chunks,
                    embedding_model="text-embedding-3-small",
                )

            cursor.execute.assert_not_called()
            cursor.executemany.assert_not_called()

        finally:
            pool_patch.stop()

    def test_database_failure_propagates_and_triggers_transaction_rollback(self):
        pool_patch, store, cursor, pool_connection = (
            self._create_store_with_cursor()
        )

        try:
            cursor.executemany.side_effect = RuntimeError(
                "Simulated chunk insertion failure"
            )

            with pytest.raises(
                RuntimeError,
                match="Simulated chunk insertion failure",
            ):
                store.save_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                    chunks=self._valid_chunks(),
                    embedding_model="text-embedding-3-small",
                )

            # The psycopg connection context manager receives the
            # exception and performs its transaction rollback.
            assert pool_connection.__exit__.call_args.args[0] is RuntimeError

        finally:
            pool_patch.stop()

class TestGetDocumentChunks:

    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()

        pool_connection = pool_mock.return_value.connection.return_value
        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor

    def _stored_chunks(self):
        return [
            {
                "chunk_key": "chunk_0",
                "chunk_text": "First document chunk.",
                "page_number": 1,
                "chunk_order": 0,
                "embedding": struct.pack(
                    "<1536f",
                    *([0.25] + [0.0] * 1535),
                ),
                "embedding_dimensions": 1536,
                "embedding_encoding": "float32-le",
            },
            {
                "chunk_key": "chunk_1",
                "chunk_text": "Second document chunk.",
                "page_number": 2,
                "chunk_order": 1,
                "embedding": struct.pack(
                    "<1536f",
                    *([0.5] + [0.0] * 1535),
                ),
                "embedding_dimensions": 1536,
                "embedding_encoding": "float32-le",
            },
        ]

    def test_loads_chunks_and_decodes_embeddings(self):
        document_id = uuid.uuid4()

        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = {"status": "ready"}
            cursor.fetchall.return_value = self._stored_chunks()

            result = store.get_document_chunks(
                document_id=document_id,
                owner_user_id="test-user",
            )

            assert len(result) == 2

            assert result[0]["id"] == "chunk_0"
            assert result[0]["text"] == "First document chunk."
            assert result[0]["page"] == 1
            assert len(result[0]["embedding"]) == 1536
            assert result[0]["embedding"][0] == pytest.approx(0.25)

            assert result[1]["id"] == "chunk_1"
            assert result[1]["text"] == "Second document chunk."
            assert result[1]["page"] == 2
            assert result[1]["embedding"][0] == pytest.approx(0.5)

            document_query = cursor.execute.call_args_list[0].args[0]
            document_parameters = cursor.execute.call_args_list[0].args[1]

            assert "docmind_documents.documents" in document_query
            assert document_parameters == (
                document_id,
                "test-user",
            )

            chunks_query = cursor.execute.call_args_list[1].args[0]
            chunks_parameters = cursor.execute.call_args_list[1].args[1]

            assert "docmind_documents.document_chunks" in chunks_query
            assert "ORDER BY chunk_order ASC" in chunks_query
            assert chunks_parameters == (
                document_id,
                "test-user",
            )

            cursor.fetchall.assert_called_once()

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_not_owned_by_user(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = None

            result = store.get_document_chunks(
                document_id=uuid.uuid4(),
                owner_user_id="another-user",
            )

            assert result is None
            cursor.execute.assert_called_once()
            cursor.fetchall.assert_not_called()

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_not_in_ready_status(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = {"status": "processing"}

            result = store.get_document_chunks(
                document_id=uuid.uuid4(),
                owner_user_id="test-user",
            )

            assert result is None
            cursor.execute.assert_called_once()
            cursor.fetchall.assert_not_called()

        finally:
            pool_patch.stop()

    def test_rejects_invalid_embedding_dimensions(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            chunks = self._stored_chunks()
            chunks[0]["embedding_dimensions"] = 10

            cursor.fetchone.return_value = {"status": "ready"}
            cursor.fetchall.return_value = chunks

            with pytest.raises(
                ValueError,
                match="embedding dimensions are invalid",
            ):
                store.get_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

        finally:
            pool_patch.stop()

    def test_rejects_unsupported_embedding_encoding(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            chunks = self._stored_chunks()
            chunks[0]["embedding_encoding"] = "float64"

            cursor.fetchone.return_value = {"status": "ready"}
            cursor.fetchall.return_value = chunks

            with pytest.raises(
                ValueError,
                match="Unsupported document embedding encoding",
            ):
                store.get_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

        finally:
            pool_patch.stop()

    def test_rejects_invalid_embedding_byte_length(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            chunks = self._stored_chunks()
            chunks[0]["embedding"] = b"invalid"

            cursor.fetchone.return_value = {"status": "ready"}
            cursor.fetchall.return_value = chunks

            with pytest.raises(
                ValueError,
                match="Stored document embedding data is invalid",
            ):
                store.get_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

        finally:
            pool_patch.stop()

    def test_rejects_zero_embedding(self):
        pool_patch, store, cursor = self._create_store_with_cursor()

        try:
            chunks = self._stored_chunks()
            chunks[0]["embedding"] = struct.pack(
                "<1536f",
                *([0.0] * 1536),
            )

            cursor.fetchone.return_value = {"status": "ready"}
            cursor.fetchall.return_value = chunks

            with pytest.raises(
                ValueError,
                match="invalid values",
            ):
                store.get_document_chunks(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

        finally:
            pool_patch.stop()

    def test_rejects_invalid_document_id(self):
        with patch("postgres_document_store.ConnectionPool") as pool_mock:
            store = PostgresDocumentStore(
                database_url=VALID_DATABASE_URL
            )

            with pytest.raises(
                ValueError,
                match="Invalid document identifier",
            ):
                store.create_document(
                    owner_user_id="test-user",
                    filename="sample.pdf",
                    sha256="a" * 64,
                    blob_name="documents/invalid.pdf",
                    size_bytes=1024,
                    document_id="not-a-valid-uuid",
                )

            pool_mock.return_value.connection.assert_not_called()

class TestDeleteDocumentRecords:
    def _create_store_with_cursor(self):
        pool_patch = patch(
            "postgres_document_store.ConnectionPool"
        )
        pool_mock = pool_patch.start()

        store = PostgresDocumentStore(
            database_url=VALID_DATABASE_URL
        )

        connection = MagicMock()
        cursor = MagicMock()
        pool_connection = pool_mock.return_value.connection.return_value

        pool_connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        return pool_patch, store, cursor, pool_connection

    def test_deletes_all_owned_document_records(self):
        document_id = uuid.uuid4()
        conversation_id = uuid.uuid4()

        pool_patch, store, cursor, _ = self._create_store_with_cursor()

        try:
            cursor.fetchone.side_effect = [
                {"document_id": document_id, "status": "deleting"},
                {"conversation_id": conversation_id},
                {"document_id": document_id},
            ]

            result = store.delete_document_records(
                document_id=document_id,
                owner_user_id="test-user",
            )

            assert result == {"document_id": document_id}
            assert cursor.execute.call_count == 6

            queries = [
                call.args[0]
                for call in cursor.execute.call_args_list
            ]

            assert "conversation_messages" in queries[2]
            assert "conversations" in queries[3]
            assert "document_chunks" in queries[4]
            assert "DELETE FROM docmind_documents.documents" in queries[5]

            assert cursor.execute.call_args_list[2].args[1] == (
                conversation_id,
                "test-user",
            )

        finally:
            pool_patch.stop()

    def test_returns_none_for_document_not_owned_by_user(self):
        pool_patch, store, cursor, _ = self._create_store_with_cursor()

        try:
            cursor.fetchone.return_value = None

            result = store.delete_document_records(
                document_id=uuid.uuid4(),
                owner_user_id="another-user",
            )

            assert result is None
            cursor.execute.assert_called_once()

        finally:
            pool_patch.stop()

    def test_rejects_document_not_in_deleting_status(self):
        pool_patch, store, cursor, pool_connection = (
            self._create_store_with_cursor()
        )

        try:
            cursor.fetchone.return_value = {
                "document_id": uuid.uuid4(),
                "status": "ready",
            }

            with pytest.raises(
                ValueError,
                match="deleting status",
            ):
                store.delete_document_records(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

            assert cursor.execute.call_count == 1
            assert pool_connection.__exit__.call_args.args[0] is ValueError

        finally:
            pool_patch.stop()

    def test_database_failure_triggers_transaction_rollback(self):
        pool_patch, store, cursor, pool_connection = (
            self._create_store_with_cursor()
        )

        try:
            cursor.fetchone.side_effect = [
                {"document_id": uuid.uuid4(), "status": "deleting"},
                {"conversation_id": uuid.uuid4()},
            ]

            cursor.execute.side_effect = [
                None,
                None,
                RuntimeError("Simulated message deletion failure"),
            ]

            with pytest.raises(
                RuntimeError,
                match="Simulated message deletion failure",
            ):
                store.delete_document_records(
                    document_id=uuid.uuid4(),
                    owner_user_id="test-user",
                )

            assert pool_connection.__exit__.call_args.args[0] is RuntimeError

        finally:
            pool_patch.stop()
