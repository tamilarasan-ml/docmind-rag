import pytest

from feedback_store import FEEDBACK_STATUSES, FeedbackStore


def test_feedback_statuses_are_defined():
    assert FEEDBACK_STATUSES == (
        "new",
        "under_review",
        "resolved",
        "closed",
    )


def test_feedback_store_is_abstract():
    with pytest.raises(TypeError):
        FeedbackStore()


def test_feedback_store_requires_all_methods():
    class IncompleteFeedbackStore(FeedbackStore):
        pass

    with pytest.raises(TypeError):
        IncompleteFeedbackStore()


def test_feedback_store_can_be_implemented():
    class InMemoryFeedbackStore(FeedbackStore):
        def submit_feedback(self, feedback):
            return True

        def list_feedback(self, *, status=None, limit=100, offset=0):
            return []

        def update_feedback_status(self, feedback_id, status):
            return True

        def close(self):
            return None

    store = InMemoryFeedbackStore()

    assert store.submit_feedback({"category": "bug"}) is True
    assert store.list_feedback() == []
    assert store.update_feedback_status("feedback-1", "resolved") is True
    assert store.close() is None