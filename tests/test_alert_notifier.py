
import smtplib
from unittest.mock import MagicMock, patch

import pytest

from alert_notifier import SMTPAlertNotifier


@pytest.fixture
def notifier():
    return SMTPAlertNotifier(
        sender="sender@example.com",
        password="test-password",
        recipient="recipient@example.com",
        smtp_host="smtp.gmail.com",
        smtp_port=587,
    )


@patch("alert_notifier.smtplib.SMTP")
def test_send_alert_success(mock_smtp, notifier):
    smtp_client = MagicMock()
    smtp_client.__enter__.return_value = smtp_client
    mock_smtp.return_value = smtp_client

    notifier.send_alert("pdf_processing_failure", "SEV-2")

    mock_smtp.assert_called_once_with(
        "smtp.gmail.com", 587, timeout=15
    )
    smtp_client.starttls.assert_called_once()
    assert "context" in smtp_client.starttls.call_args.kwargs
    smtp_client.login.assert_called_once_with(
        "sender@example.com", "test-password"
    )
    smtp_client.send_message.assert_called_once()

    message = smtp_client.send_message.call_args.args[0]
    assert "DOCMIND Alert" in message.get_content()
    assert "pdf_processing_failure" in message.get_content()
    assert message["To"] == "recipient@example.com"


@patch("alert_notifier.smtplib.SMTP")
def test_send_recovery_success(mock_smtp, notifier):
    smtp_client = MagicMock()
    smtp_client.__enter__.return_value = smtp_client
    mock_smtp.return_value = smtp_client

    notifier.send_recovery("pdf_processing_failure", "SEV-2")

    smtp_client.send_message.assert_called_once()

    message = smtp_client.send_message.call_args.args[0]
    assert "DOCMIND Recovery" in message.get_content()
    assert "alert condition has cleared" in message.get_content()


@patch("alert_notifier.smtplib.SMTP")
def test_smtp_failure_is_reraised(mock_smtp, notifier):
    smtp_client = MagicMock()
    smtp_client.__enter__.return_value = smtp_client
    smtp_client.send_message.side_effect = smtplib.SMTPException(
        "Simulated SMTP failure"
    )
    mock_smtp.return_value = smtp_client

    with pytest.raises(smtplib.SMTPException):
        notifier.send_alert("ai_response_failure", "SEV-2")


def test_missing_configuration_is_rejected(monkeypatch):
    for name in (
        "DOCMIND_ALERT_EMAIL",
        "DOCMIND_ALERT_EMAIL_PASSWORD",
        "DOCMIND_ALERT_RECIPIENT",
        "DOCMIND_SMTP_HOST",
        "DOCMIND_SMTP_PORT",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="SMTP configuration is incomplete"):
        SMTPAlertNotifier()


def test_invalid_smtp_port_is_rejected():
    with pytest.raises(ValueError, match="Invalid SMTP port"):
        SMTPAlertNotifier(
            sender="sender@example.com",
            password="test-password",
            recipient="recipient@example.com",
            smtp_host="smtp.gmail.com",
            smtp_port="invalid",
        )


def test_out_of_range_smtp_port_is_rejected():
    with pytest.raises(ValueError, match="Invalid SMTP port"):
        SMTPAlertNotifier(
            sender="sender@example.com",
            password="test-password",
            recipient="recipient@example.com",
            smtp_host="smtp.gmail.com",
            smtp_port=70000,
        )


def test_invalid_timeout_is_rejected():
    with pytest.raises(ValueError, match="SMTP timeout"):
        SMTPAlertNotifier(
            sender="sender@example.com",
            password="test-password",
            recipient="recipient@example.com",
            smtp_host="smtp.gmail.com",
            smtp_port=587,
            timeout=0,
        )

@patch("alert_notifier.smtplib.SMTP_SSL")
def test_send_alert_success_with_implicit_tls(mock_smtp_ssl):
    smtp_client = MagicMock()
    smtp_client.__enter__.return_value = smtp_client
    mock_smtp_ssl.return_value = smtp_client

    notifier = SMTPAlertNotifier(
        sender="sender@example.com",
        password="test-password",
        recipient="recipient@example.com",
        smtp_host="smtp.gmail.com",
        smtp_port=465,
    )

    notifier.send_alert("pdf_processing_failure", "SEV-2")

    mock_smtp_ssl.assert_called_once()
    assert mock_smtp_ssl.call_args.args == (
        "smtp.gmail.com",
        465,
    )
    assert "context" in mock_smtp_ssl.call_args.kwargs

    smtp_client.login.assert_called_once_with(
        "sender@example.com",
        "test-password",
    )
    smtp_client.send_message.assert_called_once()
    smtp_client.starttls.assert_not_called()
