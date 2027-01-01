
"""Owner authorization for DOCMIND feedback management."""

import os
import re

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


OWNER_IDS_ENV = "DOCMIND_FEEDBACK_OWNER_IDS"
USER_ID_PATTERN = re.compile(r"^[a-f0-9]{64}$")


class FeedbackAuthorizationError(PermissionError):
    """Raised when a user is not authorized to manage feedback."""


def _get_configured_owner_ids():
    """Read owner configuration from Streamlit Secrets or environment."""

    try:
        configured_ids = st.secrets.get(OWNER_IDS_ENV, "")
    except StreamlitSecretNotFoundError:
        configured_ids = ""

    if not isinstance(configured_ids, str) or not configured_ids.strip():
        configured_ids = os.getenv(OWNER_IDS_ENV, "")

    return configured_ids


def get_feedback_owner_ids():
    """Return only valid, configured owner IDs."""

    configured_ids = _get_configured_owner_ids()

    return {
        value.strip()
        for value in configured_ids.split(",")
        if USER_ID_PATTERN.fullmatch(value.strip())
    }


def is_feedback_owner(user_id):
    """Check whether a valid authenticated user is a configured owner."""

    if not isinstance(user_id, str):
        return False

    if not USER_ID_PATTERN.fullmatch(user_id):
        return False

    return user_id in get_feedback_owner_ids()


def require_feedback_owner(user_id):
    """Enforce owner authorization or raise an exception."""

    if not is_feedback_owner(user_id):
        raise FeedbackAuthorizationError(
            "You are not authorized to manage feedback."
        )


def list_feedback_for_owner(
    store,
    user_id,
    *,
    status=None,
    limit=100,
    offset=0,
):
    """List feedback only after verifying owner authorization."""

    require_feedback_owner(user_id)

    return store.list_feedback(
        status=status,
        limit=limit,
        offset=offset,
    )


def update_feedback_status_for_owner(
    store,
    user_id,
    feedback_id,
    status,
):
    """Update feedback status only after verifying owner authorization."""

    require_feedback_owner(user_id)

    return store.update_feedback_status(feedback_id, status)
