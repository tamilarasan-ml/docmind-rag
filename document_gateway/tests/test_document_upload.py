import json
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import routes


def make_request(uploaded_file=None):
    req = Mock()
    req.files = {"file": uploaded_file} if uploaded_file else {}
    return req


def test_valid_pdf_upload_uses_authenticated_owner(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.pdf"
    uploaded_file.read.return_value = b"%PDF-1.7 test content"

    service = Mock()
    service.upload_document.return_value = {
        "document": {"document_id": "doc-001", "status": "ready"},
        "conversation": {"conversation_id": "conv-001"},
        "chunk_count": 5,
    }

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=lambda: service,
    )

    assert result.status_code == 201

    payload = json.loads(result.get_body())
    assert payload["document"]["document_id"] == "doc-001"
    assert payload["chunk_count"] == 5

    service.upload_document.assert_called_once_with(
        owner_user_id="verified-user-123",
        filename="report.pdf",
        pdf_bytes=b"%PDF-1.7 test content",
    )
    service.close.assert_called_once()


def test_upload_rejects_missing_file(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    service_factory = Mock()

    result = routes.upload_document_handler(
        make_request(),
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()


def test_upload_rejects_non_pdf_filename(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.exe"

    service_factory = Mock()

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()


def test_upload_rejects_invalid_pdf_content(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.pdf"
    uploaded_file.read.return_value = b"not a PDF"

    service_factory = Mock()

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()


def test_unauthenticated_upload_is_rejected(monkeypatch):
    from routes import GatewayAuthenticationError

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        Mock(side_effect=GatewayAuthenticationError("Unauthorized")),
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.pdf"
    uploaded_file.read.return_value = b"%PDF-1.7 test content"

    service_factory = Mock()

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_upload_closes_service_after_processing_failure(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.pdf"
    uploaded_file.read.return_value = b"%PDF-1.7 test content"

    service = Mock()
    service.upload_document.side_effect = RuntimeError("Processing failed")

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()

def test_upload_accepts_pdf_at_exact_size_limit(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "report.pdf"
    uploaded_file.read.return_value = (
        b"%PDF-" + b"A" * (routes.MAX_UPLOAD_BYTES - 5)
    )

    service = Mock()
    service.upload_document.return_value = {
        "document": {"document_id": "doc-limit", "status": "ready"},
        "conversation": {"conversation_id": "conv-limit"},
        "chunk_count": 5,
    }

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=lambda: service,
    )

    assert result.status_code == 201
    service.upload_document.assert_called_once()
    service.close.assert_called_once()


def test_upload_rejects_pdf_one_byte_over_size_limit(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    uploaded_file = Mock()
    uploaded_file.filename = "large-report.pdf"
    uploaded_file.read.return_value = (
        b"%PDF-" + b"A" * (routes.MAX_UPLOAD_BYTES - 4)
    )

    service_factory = Mock()

    result = routes.upload_document_handler(
        make_request(uploaded_file),
        service_factory=service_factory,
    )

    assert result.status_code == 413

    payload = json.loads(result.get_body())
    assert "10 MB" in payload["error"]

    service_factory.assert_not_called()
