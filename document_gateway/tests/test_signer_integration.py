import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "document_gateway"))

from document_gateway_signer import create_gateway_assertion
from identity_security import validate_identity_assertion


SECRET = "test-only-secret-that-is-at-least-32-characters"


def test_streamlit_google_assertion_is_accepted_by_gateway(monkeypatch):
    monkeypatch.setenv("DOCMIND_IDENTITY_ASSERTION_SECRET", SECRET)

    token = create_gateway_assertion(
        provider="google",
        identity_issuer="https://accounts.google.com",
        subject="integration-test-user",
    )

    identity = validate_identity_assertion(token)

    assert identity["provider"] == "google"
    assert identity["subject"] == "integration-test-user"


def test_streamlit_microsoft_assertion_is_accepted_by_gateway(monkeypatch):
    import uuid

    monkeypatch.setenv("DOCMIND_IDENTITY_ASSERTION_SECRET", SECRET)

    tenant_id = str(uuid.uuid4())

    token = create_gateway_assertion(
        provider="microsoft",
        identity_issuer=(
            f"https://login.microsoftonline.com/{tenant_id}/v2.0"
        ),
        subject="integration-test-user",
    )

    identity = validate_identity_assertion(token)

    assert identity["provider"] == "microsoft"
    assert identity["subject"] == "integration-test-user"


def test_signer_rejects_unsupported_provider(monkeypatch):
    monkeypatch.setenv("DOCMIND_IDENTITY_ASSERTION_SECRET", SECRET)

    with pytest.raises(Exception):
        create_gateway_assertion(
            provider="unsupported",
            identity_issuer="https://accounts.google.com",
            subject="integration-test-user",
        )


def test_signer_rejects_missing_secret(monkeypatch):
    monkeypatch.delenv("DOCMIND_IDENTITY_ASSERTION_SECRET", raising=False)

    with pytest.raises(Exception):
        create_gateway_assertion(
            provider="google",
            identity_issuer="https://accounts.google.com",
            subject="integration-test-user",
        )
