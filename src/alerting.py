import math
import time


class AlertManager:
    """Persistent threshold and notification manager for DOCMIND."""

    CLAIM_LEASE_SECONDS = 120

    def __init__(self, notifier, rules, store, clock=None):
        self.notifier = notifier
        self.rules = rules
        self.store = store
        self.clock = clock if clock is not None else time.time

    @staticmethod
    def _valid_threshold(threshold):
        return (
            not isinstance(threshold, bool)
            and isinstance(threshold, int)
            and threshold >= 1
        )

    @staticmethod
    def _valid_window(window):
        return (
            not isinstance(window, bool)
            and isinstance(window, (int, float))
            and math.isfinite(window)
            and window >= 0
        )

    def _events_for_rule(self, event_type, rule, timestamp):
        """Return eligible event timestamps for the rule's detection mode."""
        mode = rule.get("detection_mode", "sliding_window")
        if mode in ("consecutive_failures", "consecutive_evaluation_failures"):
            events = self.store.get_events_since_reset(event_type)
        else:
            events = self.store.get_events(event_type)

        window = rule["window_seconds"]
        if mode == "consecutive_evaluation_failures" and window == 0:
            cutoff = float("-inf")
        else:
            cutoff = timestamp - window

        return [
            event_timestamp
            for event_timestamp in events
            if cutoff <= event_timestamp <= timestamp
        ]

    def record_event(self, event_type, timestamp, metadata=None):
        """Persist a failure/incident event and evaluate its threshold."""
        try:
            rule = self.rules.get(event_type)
            if not rule:
                return

            window = rule.get("window_seconds")
            threshold = rule.get("threshold")
            severity = rule.get("severity")
            mode = rule.get("detection_mode", "sliding_window")

            if not self._valid_threshold(threshold):
                return
            if not self._valid_window(window):
                return
            if mode not in (
                "sliding_window",
                "consecutive_failures",
                "consecutive_evaluation_failures",
                "immediate_confirmed_incident",
            ):
                return

            # Security/isolation incidents must be explicitly confirmed by a
            # trusted caller. Do not persist or forward the metadata itself.
            if mode == "immediate_confirmed_incident":
                if not isinstance(metadata, dict) or metadata.get("confirmed") is not True:
                    return

            self.store.record_event(event_type, timestamp)

            if mode == "sliding_window":
                self.store.prune_events(event_type, timestamp, window)

            eligible_events = self._events_for_rule(
                event_type, rule, timestamp
            )
            if len(eligible_events) < threshold:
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

    def record_success(self, event_type, timestamp):
        """Reset only this event type's streak and evaluate alert recovery."""
        try:
            rule = self.rules.get(event_type)
            if not rule:
                return

            mode = rule.get("detection_mode", "sliding_window")
            if mode not in (
                "consecutive_failures",
                "consecutive_evaluation_failures",
            ):
                return

            self.store.reset_event_streak(event_type, timestamp)
            self.evaluate_recovery(event_type, timestamp)
        except Exception:
            # A support/alerting failure must not interrupt the application.
            return

    def evaluate_recovery(self, event_type, timestamp):
        """Create a recovery notification when the rule's condition clears."""
        try:
            rule = self.rules.get(event_type)
            if not rule:
                return

            mode = rule.get("detection_mode", "sliding_window")
            if mode not in (
                "sliding_window",
                "consecutive_failures",
                "consecutive_evaluation_failures",
            ):
                return

            threshold = rule["threshold"]
            window = rule["window_seconds"]
            alert = self.store.get_alert(event_type)

            if not alert or alert["status"] != "active":
                return

            if mode == "sliding_window":
                self.store.prune_events(event_type, timestamp, window)

            eligible_events = self._events_for_rule(
                event_type, rule, timestamp
            )
            if len(eligible_events) >= threshold:
                return

            # Consecutive-mode recovery is driven by record_success(), which
            # persists a reset boundary before reaching this evaluation.
            if mode in (
                "consecutive_failures",
                "consecutive_evaluation_failures",
            ) and eligible_events:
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

    def process_pending_notifications(
        self,
        timestamp,
        limit=50,
        job_id=None,
    ):
        """Claim and process due jobs; optionally target one specific job."""
        processed = 0

        try:
            jobs = self.store.claim_notification_jobs(
                current_timestamp=timestamp,
                limit=limit,
                lease_seconds=self.CLAIM_LEASE_SECONDS,
                job_id=job_id,
            )

            for job in jobs:
                try:
                    if self._deliver_job(job):
                        processed += 1
                except Exception:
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
        """Create a persistent notification job without delivering it."""
        try:
            job_id = self.store.create_notification_job(
                event_type=event_type,
                notification_type=notification_type,
                alert_created_at=alert_created_at,
                current_timestamp=timestamp,
            )

            if job_id is None:
                return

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

        try:
            completion_timestamp = self.clock()
        except Exception:
            return False

        return self._record_delivery_result(
            job=job,
            timestamp=completion_timestamp,
            success=success,
            claim_token=claim_token,
        )

    def _record_delivery_result(self, job, timestamp, success, claim_token):
        """Persist outcome only while this worker owns the active claim."""
        event_type = job["event_type"]
        notification_type = job["notification_type"]

        try:
            recorded = self.store.record_job_attempt(
                job_id=job["id"],
                timestamp=timestamp,
                success=success,
                claim_token=claim_token,
                error_code=None if success else "NOTIFICATION_DELIVERY_FAILED",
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
