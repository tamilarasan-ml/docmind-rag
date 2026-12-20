"""Focused tests for the DOCMIND PR-08 notification worker."""
import os
import tempfile
import time
from pathlib import Path

from alert_store import AlertStore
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
        store.cleanup_retention.assert_not_called()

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
        store = self.make_store()
        store_factory = MagicMock(return_value=store)

        notification_worker.run_worker(
            database_url=self.database_url,
            notifier=MagicMock(),
            store_factory=store_factory,
        )

        constructor_kwargs = store_factory.call_args.kwargs

        self.assertNotIn("initialize_schema", constructor_kwargs)
        self.assertEqual(constructor_kwargs["min_size"], 1)
        self.assertEqual(constructor_kwargs["max_size"], 5)

        # Verify the worker does not invoke schema initialization afterward.
        store.initialize_schema.assert_not_called()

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


    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_WORKER_BATCH_SIZE": "10"},
        clear=True,
    )
    def test_worker_delivers_pending_job_using_real_alert_manager(self):
        event_type = "pdf_processing_failure"
        severity = "SEV-2"
        created_at = time.time() - 10

        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "worker_test.db"
            sqlite_store = AlertStore(str(database_path))

            # Prepare an active alert and its pending notification job.
            self.assertTrue(
                sqlite_store.activate_alert(
                    event_type=event_type,
                    severity=severity,
                    timestamp=created_at,
                )
            )

            job_id = sqlite_store.create_notification_job(
                event_type=event_type,
                notification_type="alert",
                alert_created_at=created_at,
                current_timestamp=created_at,
            )

            self.assertIsNotNone(job_id)

            class WorkerStoreAdapter:
                """Adapt SQLite storage to the worker's connectivity check."""

                def __init__(self, delegate, notification_job_id):
                    self.delegate = delegate
                    self.notification_job_id = notification_job_id
                    self.pool = MagicMock()
                    self.closed = False
                    self.snapshot = None

                    connection = MagicMock()
                    cursor = MagicMock()

                    connection.cursor.return_value.__enter__.return_value = (
                        cursor
                    )
                    cursor.fetchone.return_value = (1,)

                    self.pool.connection.return_value.__enter__.return_value = (
                        connection
                    )

                def __getattr__(self, name):
                    return getattr(self.delegate, name)

                def close(self):
                    # Capture persisted state before closing SQLite.
                    self.snapshot = {
                        "job": self.delegate.get_notification_job(
                            self.notification_job_id
                        ),
                        "attempts": self.delegate.get_notification_attempts(
                            self.notification_job_id
                        ),
                        "alert": self.delegate.get_alert(event_type),
                    }

                    self.delegate.close()
                    self.closed = True

            worker_store = WorkerStoreAdapter(sqlite_store, job_id)
            notifier = MagicMock()

            result = notification_worker.run_worker(
                database_url=self.database_url,
                notifier=notifier,
                store_factory=lambda *args, **kwargs: worker_store,
                clock=time.time,
                job_id=job_id,
            )

            # Worker reports one successfully recorded delivery.
            self.assertEqual(result, 1)

            # The real AlertManager invoked the notifier.
            notifier.send_alert.assert_called_once_with(
                event_type=event_type,
                severity=severity,
            )
            notifier.send_recovery.assert_not_called()

            # Verify persisted job and delivery history.
            self.assertTrue(worker_store.closed)

            job = worker_store.snapshot["job"]
            self.assertEqual(job["status"], "sent")
            self.assertEqual(job["attempts"], 1)
            self.assertIsNotNone(job["sent_at"])
            self.assertIsNotNone(job["last_attempt_at"])
            self.assertIsNone(job["claim_token"])
            self.assertIsNone(job["lease_until"])

            attempts = worker_store.snapshot["attempts"]
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["outcome"], "sent")
            self.assertEqual(attempts[0]["attempt_number"], 1)

            # Alert-level notification tracking is also updated.
            alert = worker_store.snapshot["alert"]
            self.assertEqual(alert["notification_status"], "sent")
            self.assertEqual(alert["notification_attempts"], 1)


    @patch.dict("os.environ", {}, clear=True)
    def test_retention_config_defaults_to_disabled(self):
        config = notification_worker.get_retention_config()

        self.assertFalse(config["enabled"])
        self.assertEqual(config["event_retention_days"], 90)
        self.assertEqual(config["notification_retention_days"], 30)
        self.assertEqual(config["batch_size"], 100)

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_RETENTION_ENABLED": "invalid"},
        clear=True,
    )
    def test_invalid_retention_enabled_value_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be true or false"):
            notification_worker.get_retention_config()

    @patch.dict(
        "os.environ",
        {
            "DOCMIND_ALERT_RETENTION_ENABLED": "false",
            "DOCMIND_ALERT_EVENT_RETENTION_DAYS": "invalid",
            "DOCMIND_ALERT_NOTIFICATION_RETENTION_DAYS": "invalid",
            "DOCMIND_ALERT_RETENTION_BATCH_SIZE": "invalid",
        },
        clear=True,
    )
    def test_invalid_retention_settings_are_ignored_when_disabled(self):
        config = notification_worker.get_retention_config()

        self.assertFalse(config["enabled"])
        self.assertEqual(config["event_retention_days"], 90)
        self.assertEqual(config["notification_retention_days"], 30)
        self.assertEqual(config["batch_size"], 100)

    @patch.dict(
        "os.environ",
        {
            "DOCMIND_ALERT_RETENTION_ENABLED": "true",
            "DOCMIND_ALERT_EVENT_RETENTION_DAYS": "0",
        },
        clear=True,
    )
    def test_zero_event_retention_days_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            notification_worker.get_retention_config()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_RETENTION_ENABLED": "true"},
        clear=True,
    )
    @patch("notification_worker.time.time", return_value=1800000000.0)
    @patch("notification_worker.AlertManager")
    def test_enabled_retention_cleanup_uses_configured_values(
        self,
        manager_class,
        mocked_time,
    ):
        store = self.make_store()
        manager_class.return_value.process_pending_notifications.return_value = 3

        store.cleanup_retention.return_value = {
            "events_deleted": 2,
            "notification_jobs_deleted": 4,
            "notification_attempts_deleted": 6,
        }

        result = notification_worker.run_worker(
            database_url=self.database_url,
            notifier=MagicMock(),
            store_factory=MagicMock(return_value=store),
        )

        self.assertEqual(result, 3)

        store.cleanup_retention.assert_called_once_with(
            current_timestamp=1800000000.0,
            event_retention_seconds=90 * 86400,
            notification_retention_seconds=30 * 86400,
            batch_size=100,
        )

        store.close.assert_called_once()

    @patch.dict(
        "os.environ",
        {"DOCMIND_ALERT_RETENTION_ENABLED": "true"},
        clear=True,
    )
    @patch("notification_worker.AlertManager")
    def test_retention_cleanup_failure_does_not_interrupt_delivery(
        self,
        manager_class,
    ):
        store = self.make_store()
        manager_class.return_value.process_pending_notifications.return_value = 3

        store.cleanup_retention.side_effect = RuntimeError(
            "Simulated cleanup failure"
        )

        with self.assertLogs(
            "docmind.notification_worker",
            level=logging.ERROR,
        ) as captured:
            result = notification_worker.run_worker(
                database_url=self.database_url,
                notifier=MagicMock(),
                store_factory=MagicMock(return_value=store),
            )

        self.assertEqual(result, 3)
        store.cleanup_retention.assert_called_once()
        store.close.assert_called_once()

        self.assertIn(
            "Retention cleanup failed",
            "\n".join(captured.output),
        )


if __name__ == "__main__":
    unittest.main()
