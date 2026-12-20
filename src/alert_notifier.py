
import os
import smtplib
import logging
import ssl
from email.message import EmailMessage


logger = logging.getLogger(__name__)


class SMTPAlertNotifier:
    """Send DOCMIND alert and recovery notifications through SMTP."""

    def __init__(
        self,
        sender=None,
        password=None,
        recipient=None,
        smtp_host=None,
        smtp_port=None,
        timeout=15,
    ):
        self.sender = sender or os.getenv("DOCMIND_ALERT_EMAIL")
        self.password = password or os.getenv("DOCMIND_ALERT_EMAIL_PASSWORD")
        self.recipient = recipient or os.getenv("DOCMIND_ALERT_RECIPIENT")
        self.smtp_host = smtp_host or os.getenv("DOCMIND_SMTP_HOST", "smtp.gmail.com")

        port_value = smtp_port or os.getenv("DOCMIND_SMTP_PORT", "587")

        try:
            self.smtp_port = int(port_value)
        except (TypeError, ValueError):
            raise ValueError("Invalid SMTP port configuration") from None

        if not 1 <= self.smtp_port <= 65535:
            raise ValueError("Invalid SMTP port configuration")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.sender,
                self.password,
                self.recipient,
                self.smtp_host,
            )
        ):
            raise ValueError("SMTP configuration is incomplete")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise ValueError("SMTP timeout must be positive")

        self.timeout = timeout

    def send_alert(self, event_type, severity):
        """Send an alert notification."""
        self._send_email(
            subject=f"[DOCMIND] {severity} alert: {event_type}",
            title="DOCMIND Alert",
            event_type=event_type,
            severity=severity,
            status="An alert threshold has been reached.",
        )

    def send_recovery(self, event_type, severity):
        """Send an alert recovery notification."""
        self._send_email(
            subject=f"[DOCMIND] Recovered: {event_type}",
            title="DOCMIND Recovery",
            event_type=event_type,
            severity=severity,
            status="The alert condition has cleared.",
        )

    def _send_email(self, subject, title, event_type, severity, status):
        """Construct and deliver a notification without sensitive data."""
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = self.recipient
        message["Subject"] = subject

        message.set_content(
            f"{title}\n\n"
            f"Application: DOCMIND\n"
            f"Event: {event_type}\n"
            f"Severity: {severity}\n"
            f"Status: {status}\n\n"
            "Please investigate using the DOCMIND operations runbook."
        )

        try:
            if self.smtp_port == 465:
                with smtplib.SMTP_SSL(
                    self.smtp_host,
                    self.smtp_port,
                    timeout=self.timeout,
                    context=ssl.create_default_context(),
                ) as smtp:
                    smtp.ehlo()
                    smtp.login(self.sender, self.password)
                    smtp.send_message(message)

            else:
                with smtplib.SMTP(
                    self.smtp_host,
                    self.smtp_port,
                    timeout=self.timeout,
                ) as smtp:
                    smtp.ehlo()
                    smtp.starttls(
                        context=ssl.create_default_context()
                    )
                    smtp.ehlo()
                    smtp.login(self.sender, self.password)
                    smtp.send_message(message)

        except (smtplib.SMTPException, OSError, TimeoutError):
            logger.exception(
                "DOCMIND notification delivery failed; "
                "event_type=%s severity=%s",
                event_type,
                severity,
            )
            raise
