import pytest
import feedback_access

from feedback_access import (
    FeedbackAuthorizationError,
    get_feedback_owner_ids,
    is_feedback_owner,
    list_feedback_for_owner,
    require_feedback_owner,
    update_feedback_status_for_owner,
)


OWNER_ID = "a" * 64
OTHER_USER_ID = "b" * 64


class FakeFeedbackStore:
    def __init__(self):
        self.list_calls = []
        self.update_calls = []

    def list_feedback(self, **kwargs):
        self.list_calls.append(kwargs)
        return [{"feedback_id": 1}]

    def update_feedback_status(self, feedback_id, status):
        self.update_calls.append((feedback_id, status))
        return {"feedback_id": feedback_id, "status": status}


def test_missing_owner_configuration_grants_no_access(monkeypatch):
    monkeypatch.delenv("DOCMIND_FEEDBACK_OWNER_IDS", raising=False)

    assert get_feedback_owner_ids() == set()
    assert is_feedback_owner(OWNER_ID) is False


def test_reads_multiple_configured_owner_ids(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_OWNER_IDS",
        f"{OWNER_ID}, {OTHER_USER_ID}",
    )

    assert get_feedback_owner_ids() == {OWNER_ID, OTHER_USER_ID}


def test_configured_owner_is_authorized(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)

    assert is_feedback_owner(OWNER_ID) is True


def test_ordinary_user_is_not_authorized(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)

    assert is_feedback_owner(OTHER_USER_ID) is False


@pytest.mark.parametrize("user_id", [None, "", 123, [], {}])
def test_invalid_user_identity_is_not_authorized(user_id, monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)

    assert is_feedback_owner(user_id) is False


def test_require_owner_rejects_unauthorized_user(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)

    with pytest.raises(FeedbackAuthorizationError):
        require_feedback_owner(OTHER_USER_ID)


def test_owner_can_list_feedback(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()

    result = list_feedback_for_owner(
        store,
        OWNER_ID,
        status="new",
        limit=20,
        offset=0,
    )

    assert result == [{"feedback_id": 1}]
    assert store.list_calls == [
        {"status": "new", "limit": 20, "offset": 0}
    ]


def test_ordinary_user_cannot_list_feedback(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()

    with pytest.raises(FeedbackAuthorizationError):
        list_feedback_for_owner(store, OTHER_USER_ID)

    assert store.list_calls == []


def test_owner_can_update_feedback_status(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()

    result = update_feedback_status_for_owner(
        store,
        OWNER_ID,
        42,
        "resolved",
    )

    assert result == {"feedback_id": 42, "status": "resolved"}
    assert store.update_calls == [(42, "resolved")]


def test_ordinary_user_cannot_update_feedback_status(monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OWNER_ID)
    store = FakeFeedbackStore()

    with pytest.raises(FeedbackAuthorizationError):
        update_feedback_status_for_owner(
            store,
            OTHER_USER_ID,
            42,
            "resolved",
        )

    assert store.update_calls == []

def test_ignores_malformed_owner_ids(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_OWNER_IDS",
        f"{OWNER_ID},invalid,{'G' * 64},{'A' * 64}",
    )

    assert get_feedback_owner_ids() == {OWNER_ID}


@pytest.mark.parametrize(
    "malformed_id",
    [
        "invalid",
        "A" * 64,
        "g" * 64,
        "a" * 63,
        "a" * 65,
    ],
)
def test_malformed_owner_identity_is_rejected(malformed_id, monkeypatch):
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", malformed_id)

    assert is_feedback_owner(malformed_id) is False


def test_owner_id_with_surrounding_spaces_is_normalized(monkeypatch):
    monkeypatch.setenv(
        "DOCMIND_FEEDBACK_OWNER_IDS",
        f"  {OWNER_ID}  ",
    )

    assert is_feedback_owner(OWNER_ID) is True

def test_reads_owner_ids_from_streamlit_secrets(monkeypatch):
    monkeypatch.delenv("DOCMIND_FEEDBACK_OWNER_IDS", raising=False)
    monkeypatch.setattr(
        feedback_access.st,
        "secrets",
        {"DOCMIND_FEEDBACK_OWNER_IDS": OWNER_ID},
    )

    assert get_feedback_owner_ids() == {OWNER_ID}


def test_environment_is_fallback_when_streamlit_secret_is_empty(monkeypatch):
    monkeypatch.setattr(
        feedback_access.st,
        "secrets",
        {"DOCMIND_FEEDBACK_OWNER_IDS": ""},
    )
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OTHER_USER_ID)

    assert get_feedback_owner_ids() == {OTHER_USER_ID}

def test_streamlit_secret_takes_precedence_over_environment(monkeypatch):
    monkeypatch.setattr(
        feedback_access.st,
        "secrets",
        {"DOCMIND_FEEDBACK_OWNER_IDS": OWNER_ID},
    )
    monkeypatch.setenv("DOCMIND_FEEDBACK_OWNER_IDS", OTHER_USER_ID)

    assert get_feedback_owner_ids() == {OWNER_ID}