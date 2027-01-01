
import hashlib
import re
import uuid
from urllib.parse import urlparse

import streamlit as st


def identify_provider(issuer):
    """Recognize supported OIDC issuer formats."""

    if not isinstance(issuer, str):
        return None

    if issuer == "https://accounts.google.com":
        return "google"

    parsed = urlparse(issuer)

    if (
        parsed.scheme != "https"
        or parsed.netloc != "login.microsoftonline.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return None

    match = re.fullmatch(
        r"/([0-9a-fA-F-]{36})/v2.0",
        parsed.path,
    )

    if not match:
        return None

    try:
        tenant_id = uuid.UUID(match.group(1))

        if str(tenant_id) == match.group(1).lower():
            return "microsoft"

    except ValueError:
        pass

    return None


def get_authenticated_user():
    """Return a validated Google or Microsoft OIDC identity."""

    user = st.user

    if not user.get("is_logged_in", False):
        return None

    issuer = user.get("iss")
    subject = user.get("sub")

    provider = identify_provider(issuer)

    if provider is None:
        return None

    if not isinstance(subject, str) or not subject.strip():
        return None

    if provider == "google":
        identity_source = f"{issuer}|{subject}"

        user_id = hashlib.sha256(
            identity_source.encode("utf-8")
        ).hexdigest()

        return {
            "user_id": user_id,
            "provider": "google",
            "identity_issuer": issuer,
            "subject": subject,
            "email": user.get("email"),
            "name": user.get("name"),
        }

    # Microsoft identity is scoped to its verified tenant.
    parsed_issuer = urlparse(issuer)
    tenant_id = parsed_issuer.path.split("/")[1]

    identity_source = f"microsoft|{tenant_id}|{subject}"

    user_id = hashlib.sha256(
        identity_source.encode("utf-8")
    ).hexdigest()

    return {
        "user_id": user_id,
        "provider": "microsoft",
        "tenant_id": tenant_id,
        "identity_issuer": issuer,
        "subject": subject,
        "email": user.get("email"),
        "name": user.get("name"),
    }


def clear_user_session_state(session_state):
    """Clear DOCMIND user-specific state before account changes or logout."""

    uploader_key = session_state.get("uploader_key", 0)

    session_state.pop(
        f"document_uploader_{uploader_key}",
        None,
    )

    session_state["messages"] = []
    session_state["document_messages"] = []
    session_state["uploaded_document_hash"] = None
    session_state["uploaded_document_name"] = None
    session_state["embedded_document_chunks"] = None
    session_state["uploaded_document_owner_id"] = None
    session_state["document_last_activity_at"] = None
    session_state["uploader_key"] = uploader_key + 1


def render_login_page():
    """Display native Google and Microsoft OIDC sign-in options."""

    st.title("DOCMIND Sign in")

    st.write(
        "Sign in with your Google or Microsoft account "
        "to access DOCMIND."
    )

    if st.button("Continue with Google", use_container_width=True):
        st.login("google")

    if st.button(
        "Continue with Microsoft",
        use_container_width=True,
    ):
        st.login("microsoft")
