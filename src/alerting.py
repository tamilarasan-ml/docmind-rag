import time


class AlertManager:
    """SQLite-backed threshold and notification manager for DOCMIND."""

    CLAIM_LEASE_SECONDS = 120

    def __init__(self, notifier, rules, store, clock=None):
        self.notifier = notifier
        self.rules = rules
        self.store = store
        # Injectable clock supports deterministic lease tests.
        self.clock = clock if clock is not None else time.time

    def record_event(self, event_type, timestamp, metadata=None):
        """Persist an event and evaluate its configured threshold."""
        try:
            rule = self.rules.get(event_type)
            if not rule:
                return

            window = rule["window_seconds"]
            threshold = rule["threshold"]
            severity = rule["severity"]

            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, int)
                or threshold < 1
            ):
                return

            if (
                isinstance(window, bool)
                or not isinstance(window, (int, float))
                or window < 0
            ):
                return

            self.store.record_event(event_type, timestamp)
            self.store.prune_events(event_type, timestamp, window)

            cutoff = timestamp - window
            recent_events = [
                event_timestamp
                for event_timestamp in self.store.get_events(event_type)
                if cutoff <= event_timestamp <= timestamp
            ]

            if len(recent_events) < threshold:
                return

            activated = self.store.activate_alert(
                event_type=event_type,
                severity=severity,
                timestamp=timestamp,
            )
            if not activated:
                return

            self._create_and_send_notification(
                event_type=event_type,
                notification_type="alert",
                alert_created_at=timestamp,
                timestamp=timestamp,
            )
        except Exception:
            # Alerting must never interrupt the application.
            return

    def evaluate_recovery(self, event_type, timestamp):
        """Create a persistent recovery notification when the alert clears."""
        try:
            rule = self.rules.get(event_type)
            if not rule:
                return

            window = rule["window_seconds"]
            threshold = rule["threshold"]
            alert = self.store.get_alert(event_type)

            if not alert or alert["status"] != "active":
                return

            self.store.prune_events(event_type, timestamp, window)
            cutoff = timestamp - window

            recent_events = [
                event_timestamp
                for event_timestamp in self.store.get_events(event_type)
                if cutoff <= event_timestamp <= timestamp
            ]

            if len(recent_events) >= threshold:
                return

            recovered = self.store.mark_recovered(
                event_type=event_type,
                timestamp=timestamp,
            )
            if not recovered:
                return

            self._create_and_send_notification(
                event_type=event_type,
                notification_type="recovery",
                alert_created_at=alert["created_at"],
                timestamp=timestamp,
            )
        except Exception:
            return

    def process_pending_notifications(self, timestamp, limit=50):
        """Claim and process due jobs; expired leases may be reclaimed."""
        processed = 0

        try:
            jobs = self.store.claim_notification_jobs(
                current_timestamp=timestamp,
                limit=limit,
                lease_seconds=self.CLAIM_LEASE_SECONDS,
            )

            for job in jobs:
                try:
                    if self._deliver_job(job):
                        processed += 1
                except Exception:
                    # Continue processing other claimed jobs.
                    continue

        except Exception:
            return processed

        return processed

    def _create_and_send_notification(
        self,
        event_type,
        notification_type,
        alert_created_at,
        timestamp,
    ):
        """Create a persistent job and process due claimed notifications."""
        try:
            job_id = self.store.create_notification_job(
                event_type=event_type,
                notification_type=notification_type,
                alert_created_at=alert_created_at,
                current_timestamp=timestamp,
            )

            if job_id is None:
                return

            self.process_pending_notifications(
                timestamp=timestamp,
                limit=50,
            )
        except Exception:
            return

    def _deliver_job(self, job):
        """Deliver a claimed job and record its result using a fresh timestamp."""
        event_type = job["event_type"]
        notification_type = job["notification_type"]
        claim_token = job.get("claim_token")

        if not claim_token:
            return False

        rule = self.rules.get(event_type)
        if not rule:
            return False

        severity = rule["severity"]

        try:
            if notification_type == "alert":
                self.notifier.send_alert(
                    event_type=event_type,
                    severity=severity,
                )
            elif notification_type == "recovery":
                self.notifier.send_recovery(
                    event_type=event_type,
                    severity=severity,
                )
            else:
                return False

            success = True

        except Exception:
            success = False

        # IMPORTANT:
        # Capture the time after SMTP returns. The original claim timestamp
        # may be stale if SMTP delivery takes longer than the lease.
        try:
            completion_timestamp = self.clock()
        except Exception:
            # Do not use stale time. Let the lease expire naturally.
            return False

        return self._record_delivery_result(
            job=job,
            timestamp=completion_timestamp,
            success=success,
            claim_token=claim_token,
        )

    def _record_delivery_result(
        self,
        job,
        timestamp,
        success,
        claim_token,
    ):
        """Persist outcome only while this worker owns the active claim."""
        event_type = job["event_type"]
        notification_type = job["notification_type"]

        try:
            recorded = self.store.record_job_attempt(
                job_id=job["id"],
                timestamp=timestamp,
                success=success,
                claim_token=claim_token,
                error_code=(
                    None if success else "NOTIFICATION_DELIVERY_FAILED"
                ),
            )

            if not recorded:
                return False

        except Exception:
            return False

        if notification_type == "alert":
            try:
                self.store.record_notification_attempt(
                    event_type=event_type,
                    timestamp=timestamp,
                    status="sent" if success else "failed",
                )
            except Exception:
                pass

        return True