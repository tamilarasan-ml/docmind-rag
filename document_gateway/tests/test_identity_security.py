import os
import sys
import time
import uuid
import hashlib
from pathlib import Path

import jwt
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from identity_security import (
    ASSERTION_AUDIENCE,
    ASSERTION_ISSUER,
    GOOGLE_ISSUER,
    IdentityAssertionError,
    validate_identity_assertion,
)

SECRET = "test-only-secret-that-is-at-least-32-characters"


@pytest.fixture(autouse=True)
def configure_secret(monkeypatch):
    monkeypatch.setenv("DOCMIND_IDENTITY_ASSERTION_SECRET", SECRET)


def create_assertion(
    provider="google",
    issuer=GOOGLE_ISSUER,
    subject="test-subject-123",
    lifetime=60,
    secret=SECRET,
):
    now = int(time.time())

    claims = {
        "iss": ASSERTION_ISSUER,
        "aud": ASSERTION_AUDIENCE,
        "sub": subject,
        "iat": now,
        "exp": now + lifetime,
        "jti": str(uuid.uuid4()),
        "provider": provider,
        "identity_issuer": issuer,
    }

    return jwt.encode(claims, secret, algorithm="HS256")


def test_valid_google_assertion_derives_expected_identity():
    token = create_assertion()

    identity = validate_identity_assertion(token)

    expected = hashlib.sha256(
        f"{GOOGLE_ISSUER}|test-subject-123".encode()
    ).hexdigest()

    assert identity["provider"] == "google"
    assert identity["user_id"] == expected
    assert identity["subject"] == "test-subject-123"


def test_valid_microsoft_assertion_derives_expected_identity():
    tenant_id = str(uuid.uuid4())
    issuer = f"https://login.microsoftonline.com/{tenant_id}/v2.0"
    token = create_assertion(
        provider="microsoft",
        issuer=issuer,
    )

    identity = validate_identity_assertion(token)

    expected = hashlib.sha256(
        f"microsoft|{tenant_id}|test-subject-123".encode()
    ).hexdigest()

    assert identity["provider"] == "microsoft"
    assert identity["user_id"] == expected


def test_invalid_signature_is_rejected():
    token = create_assertion(secret="different-test-secret-that-is-long-enough")

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_unsupported_provider_is_rejected():
    token = create_assertion(provider="unsupported")

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_invalid_google_issuer_is_rejected():
    token = create_assertion(issuer="https://attacker.example")

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_invalid_microsoft_issuer_is_rejected():
    token = create_assertion(
        provider="microsoft",
        issuer="https://login.microsoftonline.com/not-a-tenant/v2.0",
    )

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_expired_assertion_is_rejected():
    token = create_assertion(lifetime=-60)

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_assertion_lifetime_over_limit_is_rejected():
    token = create_assertion(lifetime=300)

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)


def test_missing_subject_is_rejected():
    now = int(time.time())
    claims = {
        "iss": ASSERTION_ISSUER,
        "aud": ASSERTION_AUDIENCE,
        "iat": now,
        "exp": now + 60,
        "jti": str(uuid.uuid4()),
        "provider": "google",
        "identity_issuer": GOOGLE_ISSUER,
    }

    token = jwt.encode(claims, SECRET, algorithm="HS256")

    with pytest.raises(IdentityAssertionError):
        validate_identity_assertion(token)

def test_assertion_expired_within_clock_skew_window_is_rejected():
    now = int(time.time())

    claims = {
        "iss": ASSERTION_ISSUER,
        "aud": ASSERTION_AUDIENCE,
        "sub": "test-subject-123",
        "iat": now - 60,
        "exp": now - 1,
        "jti": str(uuid.uuid4()),
        "provider": "google",
        "identity_issuer": GOOGLE_ISSUER,
    }

    token = jwt.encode(claims, SECRET, algorithm="HS256")

    with pytest.raises(
        IdentityAssertionError,
        match="expired",
    ):
        validate_identity_assertion(token)