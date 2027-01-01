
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


def test_delete_document_success(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.delete_document.return_value = True

    result = routes.delete_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 200

    payload = json.loads(result.get_body())

    assert payload["deleted"] is True
    assert payload["document_id"] == "doc-123"

    service.delete_document.assert_called_once_with(
        document_id="doc-123",
        owner_user_id="authenticated-owner",
    )
    service.close.assert_called_once()


def test_delete_document_returns_404_when_not_found_or_not_owned(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.delete_document.return_value = False

    result = routes.delete_document_handler(
        fake_request,
        "missing-document",
        service_factory=lambda: service,
    )

    assert result.status_code == 404

    payload = json.loads(result.get_body())
    assert payload["error"] == "Document not found."

    service.close.assert_called_once()


def test_delete_document_rejects_unauthenticated_request(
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

    result = routes.delete_document_handler(
        fake_request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_delete_document_handles_service_failure(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.delete_document.side_effect = RuntimeError(
        "Database or Blob failure"
    )

    result = routes.delete_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()
