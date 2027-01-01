
import hashlib
import os
import re
import time
import uuid

import jwt


ASSERTION_ISSUER = "docmind-streamlit"
ASSERTION_AUDIENCE = "docmind-document-gateway"
MAX_ASSERTION_LIFETIME_SECONDS = 120
CLOCK_SKEW_SECONDS = 30

GOOGLE_ISSUER = "https://accounts.google.com"
MICROSOFT_ISSUER_PATTERN = re.compile(
    r"^https://login\.microsoftonline\.com/"
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12})/v2\.0$"
)


class IdentityAssertionError(ValueError):
    """Raised when an identity assertion is invalid."""


def _required_secret() -> str:
    secret = os.environ.get("DOCMIND_IDENTITY_ASSERTION_SECRET")

    if not secret or len(secret) < 32:
        raise IdentityAssertionError(
            "Identity assertion verification is not configured."
        )

    return secret


def _derive_user_id(provider: str, issuer: str, subject: str) -> str:
    if provider == "google":
        identity = f"{issuer}|{subject}"
    else:
        tenant_match = MICROSOFT_ISSUER_PATTERN.fullmatch(issuer)

        if not tenant_match:
            raise IdentityAssertionError("Invalid Microsoft issuer.")

        tenant_id = str(uuid.UUID(tenant_match.group(1)))
        identity = f"microsoft|{tenant_id}|{subject}"

    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def validate_identity_assertion(token: str) -> dict:
    """Verify a signed Streamlit assertion and derive the internal identity."""

    if not isinstance(token, str) or not token.strip():
        raise IdentityAssertionError("Identity assertion is required.")

    try:
        claims = jwt.decode(
            token,
            _required_secret(),
            algorithms=["HS256"],
            issuer=ASSERTION_ISSUER,
            audience=ASSERTION_AUDIENCE,
            leeway=CLOCK_SKEW_SECONDS,
            options={
                "require": [
                    "iss",
                    "aud",
                    "sub",
                    "iat",
                    "exp",
                    "jti",
                    "provider",
                    "identity_issuer",
                ]
            },
        )
    except IdentityAssertionError:
        raise
    except jwt.PyJWTError as exc:
        raise IdentityAssertionError(
            "Identity assertion verification failed."
        ) from exc

    now = int(time.time())
    issued_at = claims["iat"]
    expires_at = claims["exp"]

    if not isinstance(issued_at, int) or not isinstance(expires_at, int):
        raise IdentityAssertionError("Invalid assertion timestamps.")

    if issued_at > now + CLOCK_SKEW_SECONDS:
        raise IdentityAssertionError("Assertion issued in the future.")

    if expires_at <= now:
        raise IdentityAssertionError("Identity assertion has expired.")

    if expires_at <= issued_at:
        raise IdentityAssertionError("Invalid assertion lifetime.")

    if expires_at - issued_at > MAX_ASSERTION_LIFETIME_SECONDS:
        raise IdentityAssertionError("Assertion lifetime exceeds the limit.")

    provider = claims["provider"]
    issuer = claims["identity_issuer"]
    subject = claims["sub"]
    jti = claims["jti"]

    if not isinstance(subject, str) or not subject.strip():
        raise IdentityAssertionError("Invalid identity subject.")

    if not isinstance(jti, str):
        raise IdentityAssertionError("Invalid assertion identifier.")

    try:
        uuid.UUID(jti)
    except (ValueError, AttributeError) as exc:
        raise IdentityAssertionError(
            "Invalid assertion identifier."
        ) from exc

    if provider == "google":
        if issuer != GOOGLE_ISSUER:
            raise IdentityAssertionError("Google issuer mismatch.")
    elif provider == "microsoft":
        if not MICROSOFT_ISSUER_PATTERN.fullmatch(issuer):
            raise IdentityAssertionError("Microsoft issuer mismatch.")
    else:
        raise IdentityAssertionError("Unsupported identity provider.")

    return {
        "user_id": _derive_user_id(provider, issuer, subject),
        "provider": provider,
        "issuer": issuer,
        "subject": subject,
        "jti": jti,
        "expires_at": expires_at,
    }
