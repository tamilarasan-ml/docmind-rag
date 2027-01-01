import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gateway_auth
from gateway_auth import (
    GatewayAuthenticationError,
    authenticate_request,
)


def make_request(token="test-assertion"):
    req = Mock()
    req.headers = {"Authorization": f"Bearer {token}"}
    return req


def test_valid_assertion_is_accepted_once(monkeypatch):
    identity = {
        "jti": "assertion-001",
        "user_id": "verified-user-123",
        "expires_at": 1800000000,
    }

    monkeypatch.setattr(
        gateway_auth,
        "validate_identity_assertion",
        lambda token: identity,
    )
    monkeypatch.setattr(
        gateway_auth,
        "consume_assertion",
        lambda **kwargs: True,
    )

    result = authenticate_request(make_request())

    assert result == identity


def test_replayed_assertion_is_rejected(monkeypatch):
    identity = {
        "jti": "assertion-001",
        "user_id": "verified-user-123",
        "expires_at": 1800000000,
    }

    monkeypatch.setattr(
        gateway_auth,
        "validate_identity_assertion",
        lambda token: identity,
    )
    monkeypatch.setattr(
        gateway_auth,
        "consume_assertion",
        lambda **kwargs: False,
    )

    with pytest.raises(
        GatewayAuthenticationError,
        match="already been used",
    ):
        authenticate_request(make_request())


def test_database_failure_does_not_allow_authentication(monkeypatch):
    identity = {
        "jti": "assertion-002",
        "user_id": "verified-user-123",
        "expires_at": 1800000000,
    }

    monkeypatch.setattr(
        gateway_auth,
        "validate_identity_assertion",
        lambda token: identity,
    )
    monkeypatch.setattr(
        gateway_auth,
        "consume_assertion",
        Mock(side_effect=RuntimeError("Database unavailable")),
    )

    with pytest.raises(RuntimeError, match="Database unavailable"):
        authenticate_request(make_request())


def test_missing_bearer_token_is_rejected():
    req = Mock()
    req.headers = {}

    with pytest.raises(GatewayAuthenticationError):
        authenticate_request(req)