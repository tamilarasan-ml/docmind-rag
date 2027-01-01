
import json
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import routes


def test_list_documents_uses_authenticated_owner(monkeypatch):
    identity = {
        "user_id": "verified-user-123",
        "provider": "google",
    }

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: identity,
    )

    service = Mock()
    service.list_documents.return_value = [
        {"document_id": "doc-001", "status": "ready"}
    ]

    result = routes.list_documents_handler(
        Mock(),
        service_factory=lambda: service,
    )

    assert result.status_code == 200
    assert json.loads(result.get_body())["documents"][0]["document_id"] == "doc-001"

    service.list_documents.assert_called_once_with("verified-user-123")
    service.close.assert_called_once()


def test_unauthorized_request_does_not_create_service(monkeypatch):
    from routes import GatewayAuthenticationError

    monkeypatch.setattr(
        routes,
        "authenticate_request",
        Mock(side_effect=GatewayAuthenticationError("Unauthorized")),
    )

    service_factory = Mock()

    result = routes.list_documents_handler(
        Mock(),
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_service_is_closed_after_database_failure(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    service = Mock()
    service.list_documents.side_effect = RuntimeError("Database unavailable")

    result = routes.list_documents_handler(
        Mock(),
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()

def test_close_failure_does_not_override_successful_response(monkeypatch):
    monkeypatch.setattr(
        routes,
        "authenticate_request",
        lambda req: {"user_id": "verified-user-123"},
    )

    service = Mock()
    service.list_documents.return_value = [
        {"document_id": "doc-001", "status": "ready"}
    ]
    service.close.side_effect = RuntimeError("Cleanup failed")

    result = routes.list_documents_handler(
        Mock(),
        service_factory=lambda: service,
    )

    assert result.status_code == 200
    assert json.loads(result.get_body()) == {
        "documents": [
            {"document_id": "doc-001", "status": "ready"}
        ]
    }
    service.close.assert_called_once()
