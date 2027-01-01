"""Create short-lived identity assertions for the DOCMIND gateway."""

import os
import time
import uuid

import jwt


ASSERTION_ISSUER = "docmind-streamlit"
ASSERTION_AUDIENCE = "docmind-document-gateway"
ASSERTION_LIFETIME_SECONDS = 60


class AssertionSigningError(RuntimeError):
    """Raised when a gateway identity assertion cannot be created."""


def create_gateway_assertion(
    *,
    provider: str,
    identity_issuer: str,
    subject: str,
) -> str:
    """
    Sign an assertion using identity claims obtained server-side
    from the existing authenticated Streamlit session.
    """

    secret = os.environ.get("DOCMIND_IDENTITY_ASSERTION_SECRET")

    if not secret or len(secret) < 32:
        raise AssertionSigningError(
            "Gateway assertion signing is not configured."
        )

    if provider not in ("google", "microsoft"):
        raise AssertionSigningError("Unsupported identity provider.")

    if not isinstance(identity_issuer, str) or not identity_issuer.strip():
        raise AssertionSigningError("Identity issuer is required.")

    if not isinstance(subject, str) or not subject.strip():
        raise AssertionSigningError("Identity subject is required.")

    now = int(time.time())

    claims = {
        "iss": ASSERTION_ISSUER,
        "aud": ASSERTION_AUDIENCE,
        "sub": subject,
        "iat": now,
        "exp": now + ASSERTION_LIFETIME_SECONDS,
        "jti": str(uuid.uuid4()),
        "provider": provider,
        "identity_issuer": identity_issuer,
    }

    try:
        return jwt.encode(claims, secret, algorithm="HS256")
    except jwt.PyJWTError as exc:
        raise AssertionSigningError(
            "Could not create gateway identity assertion."
        ) from exc
