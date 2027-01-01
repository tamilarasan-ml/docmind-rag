
import json
import sys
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


@pytest.fixture
def authenticated_owner(monkeypatch):
    identity = {
        "user_id": "authenticated-owner",
        "provider": "google",
    }

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: identity,
    )

    return identity


def test_retry_document_success(
    fake_request,
    authenticated_owner,
):
    retry_result = {
        "document": {
            "document_id": "doc-123",
            "status": "ready",
        },
        "conversation": {
            "conversation_id": "conversation-123",
        },
        "chunk_count": 12,
    }

    service = Mock()
    service.retry_document.return_value = retry_result

    result = routes.retry_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 200

    payload = json.loads(result.get_body())

    assert payload["document"] == retry_result["document"]
    assert payload["conversation"] == retry_result["conversation"]
    assert payload["chunk_count"] == 12

    service.retry_document.assert_called_once_with(
        document_id="doc-123",
        owner_user_id="authenticated-owner",
    )
    service.close.assert_called_once()


def test_retry_document_returns_404_when_document_not_found(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.retry_document.return_value = None

    result = routes.retry_document_handler(
        fake_request,
        "missing-document",
        service_factory=lambda: service,
    )

    assert result.status_code == 404

    payload = json.loads(result.get_body())
    assert payload["error"] == "Document not found."

    service.close.assert_called_once()


def test_retry_document_rejects_unauthenticated_request(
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

    result = routes.retry_document_handler(
        fake_request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_retry_document_handles_invalid_document_state(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.retry_document.side_effect = ValueError(
        "Only failed documents can be retried."
    )

    result = routes.retry_document_handler(
        fake_request,
        "doc-ready",
        service_factory=lambda: service,
    )

    assert result.status_code == 400
    service.close.assert_called_once()


def test_retry_document_handles_unexpected_error(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.retry_document.side_effect = RuntimeError(
        "Document processing failed"
    )

    result = routes.retry_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()
