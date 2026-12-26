import pytest

from feedback_service import validate_feedback_submission


VALID_USER_ID = "a" * 64


def test_accepts_valid_feedback():
    result = validate_feedback_submission(
        user_id=VALID_USER_ID,
        provider="google",
        category="bug",
        rating=4,
        comments="The PDF upload takes too long.",
    )

    assert result == {
        "user_id": VALID_USER_ID,
        "provider": "google",
        "category": "bug",
        "rating": 4,
        "comments": "The PDF upload takes too long.",
    }


def test_accepts_feedback_without_rating():
    result = validate_feedback_submission(
        user_id=VALID_USER_ID,
        provider="microsoft",
        category="usability",
        comments="The interface is easy to understand.",
    )

    assert result["rating"] is None


@pytest.mark.parametrize("rating", [0, 6, -1, True, 4.5, "5"])
def test_rejects_invalid_rating(rating):
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id=VALID_USER_ID,
            provider="google",
            category="general",
            rating=rating,
            comments="Feedback.",
        )


@pytest.mark.parametrize(
    "category",
    ["", "invalid", "security", None],
)
def test_rejects_invalid_category(category):
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id=VALID_USER_ID,
            provider="google",
            category=category,
            comments="Feedback.",
        )


@pytest.mark.parametrize(
    "provider",
    ["", "invalid", None],
)
def test_rejects_invalid_provider(provider):
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id=VALID_USER_ID,
            provider=provider,
            category="general",
            comments="Feedback.",
        )


def test_rejects_invalid_user_id():
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id="invalid",
            provider="google",
            category="general",
            comments="Feedback.",
        )


def test_rejects_blank_comments():
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id=VALID_USER_ID,
            provider="google",
            category="general",
            comments="   ",
        )


def test_rejects_comments_over_limit():
    with pytest.raises(ValueError):
        validate_feedback_submission(
            user_id=VALID_USER_ID,
            provider="google",
            category="general",
            comments="x" * 2001,
        )


def test_normalizes_provider_category_and_comments():
    result = validate_feedback_submission(
        user_id=VALID_USER_ID,
        provider=" GOOGLE ",
        category=" BUG ",
        comments="  Login issue.  ",
    )

    assert result["provider"] == "google"
    assert result["category"] == "bug"
    assert result["comments"] == "Login issue."