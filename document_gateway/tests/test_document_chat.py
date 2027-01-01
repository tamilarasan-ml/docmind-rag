
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


GATEWAY_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GATEWAY_DIR))

import routes


class FakeRequest:
    def __init__(self, payload=None, invalid_json=False):
        self.headers = {"Authorization": "Bearer valid-token"}
        self.payload = payload
        self.invalid_json = invalid_json

    def get_json(self):
        if self.invalid_json:
            raise ValueError("Invalid JSON")
        return self.payload


@pytest.fixture
def fake_request():
    return FakeRequest(
        payload={"question": "Summarize this document"}
    )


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


def make_opened_document():
    return {
        "document": {
            "document_id": "doc-123",
            "status": "ready",
        },
        "conversation": {
            "conversation_id": "conversation-123",
        },
        "messages": [],
        "chunks": [
            {"id": "chunk-1", "text": "Private document content"}
        ],
    }


def test_chat_document_uses_authenticated_owner_and_existing_chunks(
    fake_request,
    authenticated_owner,
):
    opened = make_opened_document()

    service = Mock()
    service.open_document.return_value = opened
    service.answer_and_save.return_value = {
        "answer": "This document describes payment processing.",
        "sources": [{"page": 1}],
        "user_message": {"role": "user", "content": "Summarize this document"},
        "assistant_message": {
            "role": "assistant",
            "content": "This document describes payment processing.",
        },
    }

    result = routes.chat_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 200

    payload = json.loads(result.get_body())

    assert payload["answer"] == (
        "This document describes payment processing."
    )
    assert payload["sources"] == [{"page": 1}]
    assert payload["user_message"]["role"] == "user"
    assert payload["assistant_message"]["role"] == "assistant"
    assert "chunks" not in payload
    assert "Private document content" not in result.get_body().decode()

    service.open_document.assert_called_once_with(
        document_id="doc-123",
        owner_user_id="authenticated-owner",
    )

    service.answer_and_save.assert_called_once_with(
        conversation_id="conversation-123",
        owner_user_id="authenticated-owner",
        question="Summarize this document",
        embedded_chunks=opened["chunks"],
    )

    service.close.assert_called_once()


def test_chat_document_returns_404_when_document_is_not_found(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.open_document.return_value = None

    result = routes.chat_document_handler(
        fake_request,
        "missing-document",
        service_factory=lambda: service,
    )

    assert result.status_code == 404
    service.answer_and_save.assert_not_called()
    service.close.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
    ],
)
def test_chat_document_rejects_invalid_questions_before_service_creation(
    payload,
    authenticated_owner,
):
    service_factory = Mock()
    request = FakeRequest(payload=payload)

    result = routes.chat_document_handler(
        request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()


def test_chat_document_rejects_invalid_json(
    authenticated_owner,
):
    service_factory = Mock()
    request = FakeRequest(invalid_json=True)

    result = routes.chat_document_handler(
        request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()


def test_chat_document_rejects_unauthenticated_request(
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

    result = routes.chat_document_handler(
        fake_request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 401
    service_factory.assert_not_called()


def test_chat_document_handles_not_ready_document(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.open_document.side_effect = ValueError(
        "The document is not ready to open."
    )

    result = routes.chat_document_handler(
        fake_request,
        "doc-processing",
        service_factory=lambda: service,
    )

    assert result.status_code == 400
    service.answer_and_save.assert_not_called()
    service.close.assert_called_once()


def test_chat_document_closes_service_after_unexpected_error(
    fake_request,
    authenticated_owner,
):
    service = Mock()
    service.open_document.return_value = make_opened_document()
    service.answer_and_save.side_effect = RuntimeError(
        "Answer generation failed"
    )

    result = routes.chat_document_handler(
        fake_request,
        "doc-123",
        service_factory=lambda: service,
    )

    assert result.status_code == 500
    service.close.assert_called_once()


def test_chat_document_rejects_question_over_length_limit(
    authenticated_owner,
):
    service_factory = Mock()
    request = FakeRequest(
        payload={"question": "A" * 10001}
    )

    result = routes.chat_document_handler(
        request,
        "doc-123",
        service_factory=service_factory,
    )

    assert result.status_code == 400
    service_factory.assert_not_called()
