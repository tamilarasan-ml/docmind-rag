"""Authentication entry point for protected DOCMIND gateway routes."""

from identity_security import (
    IdentityAssertionError,
    validate_identity_assertion,
)
from replay_store import consume_assertion


class GatewayAuthenticationError(ValueError):
    """Raised when gateway authentication fails."""


def authenticate_request(req):
    """Validate the bearer assertion and consume its unique identifier."""

    authorization = req.headers.get("Authorization", "")

    scheme, separator, token = authorization.partition(" ")

    if not separator or scheme.lower() != "bearer" or not token.strip():
        raise GatewayAuthenticationError(
            "A valid bearer assertion is required."
        )

    try:
        identity = validate_identity_assertion(token.strip())

        first_use = consume_assertion(
            jti=identity["jti"],
            user_id=identity["user_id"],
            expires_at=identity["expires_at"],
        )

        if not first_use:
            raise GatewayAuthenticationError(
                "Identity assertion has already been used."
            )

        return identity

    except IdentityAssertionError as exc:
        raise GatewayAuthenticationError(str(exc)) from exc
