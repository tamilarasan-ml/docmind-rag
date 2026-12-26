"""Application service for DOCMIND user feedback."""

from feedback_access import (
    list_feedback_for_owner,
    update_feedback_status_for_owner,
)
from feedback_service import validate_feedback_submission


class FeedbackManager:
    """Coordinate feedback validation, persistence, and authorization."""

    def __init__(self, store):
        if store is None:
            raise ValueError("A feedback store is required.")

        self.store = store

    def submit_feedback(
        self,
        *,
        authenticated_user_id,
        provider,
        category,
        comments,
        rating=None,
    ):
        """Validate and submit feedback for the authenticated user."""

        feedback = validate_feedback_submission(
            user_id=authenticated_user_id,
            provider=provider,
            category=category,
            rating=rating,
            comments=comments,
        )

        return self.store.submit_feedback(feedback)

    def list_feedback(
        self,
        *,
        authenticated_user_id,
        status=None,
        limit=100,
        offset=0,
    ):
        """List feedback after enforcing owner authorization."""

        return list_feedback_for_owner(
            self.store,
            authenticated_user_id,
            status=status,
            limit=limit,
            offset=offset,
        )

    def update_feedback_status(
        self,
        *,
        authenticated_user_id,
        feedback_id,
        status,
    ):
        """Update feedback status after enforcing owner authorization."""

        return update_feedback_status_for_owner(
            self.store,
            authenticated_user_id,
            feedback_id,
            status,
        )

    def close(self):
        """Release the underlying store resources."""

        self.store.close()