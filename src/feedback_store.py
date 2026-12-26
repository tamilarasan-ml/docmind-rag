"""Storage interface for DOCMIND user feedback."""

from abc import ABC, abstractmethod


FEEDBACK_STATUSES = (
    "new",
    "under_review",
    "resolved",
    "closed",
)


class FeedbackStore(ABC):
    """Abstract interface for feedback persistence.

    Implementations must not initialize or modify database schemas
    automatically.
    """

    @abstractmethod
    def submit_feedback(self, feedback):
        """Persist one validated feedback submission."""
        raise NotImplementedError

    @abstractmethod
    def list_feedback(self, *, status=None, limit=100, offset=0):
        """Retrieve feedback for an authorized owner."""
        raise NotImplementedError

    @abstractmethod
    def update_feedback_status(self, feedback_id, status):
        """Update the review status of a feedback submission."""
        raise NotImplementedError

    @abstractmethod
    def close(self):
        """Release persistence resources."""
        raise NotImplementedError