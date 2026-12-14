
"""Focused tests for the DOCMIND PR-08 notification worker."""

import logging
import unittest
from unittest.mock import MagicMock, patch

import notification_worker


class TestNotificationWorker(unittest.TestCase):

    def setUp(self):
        self.database_url = (
            "postgresql://test_user:test_password@localhost/test_db"
        )

    def make_store(self):
        store = MagicMock()
        connection_context = MagicMock()
        cursor_context = MagicMock()

        store.pool.connection.return_value.__enter__.return_value = (
            connection_context
        )
        connection_context.cursor.return_value.__enter__.return_value = (
            cursor_context
        )

        return store

    @patch.dict("os.environ", {}, clear=True)
    def test_missing_database_configuration_fails_safely(self):
        with self.assertRaisesRegex(
            RuntimeError,
            "DOCMIND_ALERT_DATABASE_URL is not configured",
        ):
            notification_worker.get_database_url()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "invalid"},
        clear=True,
    )
    def test_invalid_batch_size_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "must be a positive integer",
        ):
            notification_worker.get_batch_size()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "0"},
        clear=True,
    )
    def test_zero_batch_size_is_rejected(self):
        with self.assertRaises(ValueError):
            notification_worker.get_batch_size()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "25"},
        clear=True,
    )
    def test_valid_batch_size_is_returned(self):
        self.assertEqual(notification_worker.get_batch_size(), 25)

    def test_database_connectivity_failure_closes_store(self):
        store = self.make_store()
        store.pool.connection.side_effect = RuntimeError(
            "Database unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Database unavailable",
        ):
            notification_worker.run_worker(
                database_url=self.database_url,
                notifier=MagicMock(),
                store_factory=MagicMock(return_value=store),
            )

        store.close.assert_called_once()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "10"},
        clear=True,
    )
    @patch("notification_worker.AlertManager")
    def test_pending_jobs_are_processed(self, manager_class):
        store = self.make_store()
        notifier = MagicMock()
        manager = manager_class.return_value
        manager.process_pending_notifications.return_value = 3

        result = notification_worker.run_worker(
            database_url=self.database_url,
            notifier=notifier,
            store_factory=MagicMock(return_value=store),
        )

        self.assertEqual(result, 3)

        manager_class.assert_called_once()
        manager.process_pending_notifications.assert_called_once()

        call_kwargs = (
            manager.process_pending_notifications.call_args.kwargs
        )
        self.assertEqual(call_kwargs["limit"], 10)
        self.assertIsInstance(call_kwargs["timestamp"], float)

        store.close.assert_called_once()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "50"},
        clear=True,
    )
    @patch("notification_worker.AlertManager")
    def test_database_pool_closes_after_processing_failure(
        self,
        manager_class,
    ):
        store = self.make_store()
        manager_class.return_value.process_pending_notifications.side_effect = (
            RuntimeError("Processing failed")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Processing failed",
        ):
            notification_worker.run_worker(
                database_url=self.database_url,
                notifier=MagicMock(),
                store_factory=MagicMock(return_value=store),
            )

        store.close.assert_called_once()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "50"},
        clear=True,
    )
    @patch("notification_worker.AlertManager")
    def test_worker_does_not_initialize_database_schema(
        self,
        manager_class,
    ):
        store_factory = MagicMock(return_value=self.make_store())

        notification_worker.run_worker(
            database_url=self.database_url,
            notifier=MagicMock(),
            store_factory=store_factory,
        )

        constructor_kwargs = store_factory.call_args.kwargs

        self.assertNotIn("initialize_schema", constructor_kwargs)
        self.assertEqual(constructor_kwargs["min_size"], 1)
        self.assertEqual(constructor_kwargs["max_size"], 5)

    @patch("notification_worker.run_worker")
    def test_main_does_not_expose_sensitive_exception_text(
        self,
        run_worker,
    ):
        secret_text = (
            "postgresql://private-user:private-password@private-host/db"
        )
        run_worker.side_effect = RuntimeError(secret_text)

        with self.assertLogs(
            "docmind.notification_worker",
            level=logging.ERROR,
        ) as captured:
            result = notification_worker.main()

        self.assertEqual(result, 1)

        logged_output = "\n".join(captured.output)
        self.assertNotIn(secret_text, logged_output)
        self.assertNotIn("private-password", logged_output)
        self.assertIn("RuntimeError", logged_output)


if __name__ == "__main__":
    unittest.main()
