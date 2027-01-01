
import sys
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


GATEWAY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATEWAY_DIR))

import routes


class FakeRequest:
    def __init__(self):
        self.headers = {"Authorization": "Bearer valid-token"}


@pytest.fixture
def fake_request():
    return FakeRequest()


def test_open_document_returns_metadata_and_messages_without_chunks(
    fake_request,
    monkeypatch,
):
    identity = {
        "user_id": "authenticated-owner",
        "provider": "google",
    }

    chunks = [
        {"id": "chunk-1", "text": "Private document content"}
    ]

    opened = {
        "document": {"document_id": "doc-123", "status": "ready"},
        "conversation": {"conversation_id": "conversation-123"},
        "messages": [{"role": "user", "content": "Summarize this PDF"}],
        "chunks": chunks,
    }

    service = Mock()
    service.open_document.return_value = opened

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: identity,
    )

    result = routes.open_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 200

    payload = json.loads(result.get_body())

    assert payload["document"] == opened["document"]
    assert payload["conversation"] == opened["conversation"]
    assert payload["messages"] == opened["messages"]
    assert "chunks" not in payload
    assert "Private document content" not in result.get_body().decode()

    service.open_document.assert_called_once_with(
        document_id="doc-123",
        owner_user_id="authenticated-owner",
    )
    service.close.assert_called_once()


def test_open_document_returns_404_when_document_is_not_found(
    fake_request,
    monkeypatch,
):
    service = Mock()
    service.open_document.return_value = None

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "authenticated-owner"},
    )

    result = routes.open_document_handler(
        fake_request,
        "missing-document",
        service_factory=lambda: service,
    )

    assert result.status_code == 404
    service.close.assert_called_once()


def test_open_document_rejects_unauthenticated_request(
    fake_request,
    monkeypatch,
):
    service_factory = Mock()

    def reject_request(req):
        raise routes.GatewayAuthenticationError("Unauthorized")

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        reject_request,
    )

    result = routes.open_document_handler(
        fake_request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_open_document_handles_not_ready_document(
    fake_request,
    monkeypatch,
):
    service = Mock()
    service.open_document.side_effect = ValueError(
        "The document is not ready to open."
    )

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "authenticated-owner"},
    )

    result = routes.open_document_handler(
        fake_request,
        "doc-processing",
        service_factory=lambda: service,
    )

    assert result.status_code == 400
    service.close.assert_called_once()


def test_open_document_closes_service_after_unexpected_error(
    fake_request,
    monkeypatch,
):
    service = Mock()
    service.open_document.side_effect = RuntimeError("Database failure")

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "authenticated-owner"},
    )

    result = routes.open_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()
