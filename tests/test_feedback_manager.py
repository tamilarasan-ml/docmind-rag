import pytest

from feedback_manager import FeedbackManager


OWNER_ID = "a" * 64
USER_ID = "b" * 64


class FakeFeedbackStore:
    def __init__(self):
        self.submissions = []
        self.list_calls = []
        self.update_calls = []
        self.closed = False

    def submit_feedback(self, feedback):
        self.submissions.append(feedback)
        return {"feedback_id": len(self.submissions), **feedback}

    def list_feedback(self, **kwargs):
        self.list_calls.append(kwargs)
        return [{"feedback_id": 1}]

    def update_feedback_status(self, feedback_id, status):
        self.update_calls.append((feedback_id, status))
        return {"feedback_id": feedback_id, "status": status}

    def close(self):
        self.closed = True


def test_manager_requires_a_store():
    with pytest.raises(ValueError):
        FeedbackManager(None)


def test_submission_uses_authenticated_user_identity():
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    result = manager.submit_feedback(
        authenticated_user_id=USER_ID,
        provider="google",
        category="bug",
        comments="The upload button did not respond.",
        rating=2,
    )

    assert result["user_id"] == USER_ID
    assert result["provider"] == "google"
    assert result["category"] == "bug"
    assert result["rating"] == 2
    assert len(store.submissions) == 1


def test_submission_normalizes_feedback_before_storage():
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    manager.submit_feedback(
        authenticated_user_id=USER_ID,
        provider=" Google ",
        category=" BUG ",
        comments="  Upload failed.  ",
    )

    assert store.submissions[0] == {
        "user_id": USER_ID,
        "provider": "google",
        "category": "bug",
        "rating": None,
        "comments": "Upload failed.",
    }


def test_invalid_submission_never_reaches_store():
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    with pytest.raises(ValueError):
        manager.submit_feedback(
            authenticated_user_id="invalid-user-id",
            provider="google",
            category="bug",
            comments="Upload failed.",
        )

    assert store.submissions == []


def test_manager_lists_feedback_for_configured_owner(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    result = manager.list_feedback(
        authenticated_user_id=OWNER_ID,
        status="new",
        limit=25,
        offset=0,
    )

    assert result == [{"feedback_id": 1}]
    assert store.list_calls == [
        {"status": "new", "limit": 25, "offset": 0}
    ]


def test_manager_rejects_ordinary_user_feedback_listing(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    from feedback_access import FeedbackAuthorizationError

    with pytest.raises(FeedbackAuthorizationError):
        manager.list_feedback(authenticated_user_id=USER_ID)

    assert store.list_calls == []


def test_manager_updates_status_for_owner(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    result = manager.update_feedback_status(
        authenticated_user_id=OWNER_ID,
        feedback_id=10,
        status="resolved",
    )

    assert result == {"feedback_id": 10, "status": "resolved"}
    assert store.update_calls == [(10, "resolved")]


def test_manager_rejects_ordinary_user_status_update(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    from feedback_access import FeedbackAuthorizationError

    with pytest.raises(FeedbackAuthorizationError):
        manager.update_feedback_status(
            authenticated_user_id=USER_ID,
            feedback_id=10,
            status="resolved",
        )

    assert store.update_calls == []


def test_manager_closes_store():
    store = FakeFeedbackStore()
    manager = FeedbackManager(store)

    manager.close()

    assert store.closed is True