"""Validation and business rules for DOCMIND user feedback."""

import re


FEEDBACK_CATEGORIES = (
    "bug",
    "feature_request",
    "usability",
    "general",
)

ALLOWED_PROVIDERS = ("google", "microsoft")
MAX_COMMENT_LENGTH = 2000
USER_ID_PATTERN = re.compile(r"^[a-f0-9]{64}$")


def validate_feedback_submission(
    *,
    user_id,
    provider,
    category,
    rating=None,
    comments=None,
):
    """Validate and normalize an authenticated user's feedback."""

    if not isinstance(user_id, str) or not USER_ID_PATTERN.fullmatch(user_id):
        raise ValueError("A valid authenticated user ID is required.")

    if not isinstance(provider, str):
        raise ValueError("A valid authentication provider is required.")

    normalized_provider = provider.strip().lower()
    if normalized_provider not in ALLOWED_PROVIDERS:
        raise ValueError("Unsupported authentication provider.")

    if not isinstance(category, str):
        raise ValueError("A valid feedback category is required.")

    normalized_category = category.strip().lower()
    if normalized_category not in FEEDBACK_CATEGORIES:
        raise ValueError("Unsupported feedback category.")

    if rating is not None:
        if isinstance(rating, bool) or not isinstance(rating, int):
            raise ValueError("Rating must be a whole number from 1 to 5.")
        if not 1 <= rating <= 5:
            raise ValueError("Rating must be between 1 and 5.")

    if not isinstance(comments, str):
        raise ValueError("Feedback comments are required.")

    normalized_comments = comments.strip()

    if not normalized_comments:
        raise ValueError("Feedback comments cannot be blank.")

    if len(normalized_comments) > MAX_COMMENT_LENGTH:
        raise ValueError(
            f"Feedback comments cannot exceed {MAX_COMMENT_LENGTH} characters."
        )

    return {
        "user_id": user_id,
        "provider": normalized_provider,
        "category": normalized_category,
        "rating": rating,
        "comments": normalized_comments,
    }