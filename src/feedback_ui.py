
"""Streamlit UI for DOCMIND user feedback."""

import logging

import streamlit as st

logger = logging.getLogger("docmind.feedback")

def render_feedback_submission(manager, authenticated_user):
    """Render the authenticated user's feedback submission form."""

    # Prevent duplicate submissions after successful submission.
    if st.session_state.get("feedback_submission_complete", False):
        st.success("Thank you. Your feedback has been submitted.")

        if st.button("Submit another response"):
            st.session_state["feedback_submission_complete"] = False
            st.rerun()

        return

    st.subheader("Share Your Feedback")

    st.caption(
        "Help us improve DOCMIND by sharing your experience, "
        "reporting an issue, or suggesting a feature."
    )

    with st.form("docmind_feedback_submission"):
        category = st.selectbox(
            "Feedback category",
            options=[
                "bug",
                "feature_request",
                "usability",
                "general",
            ],
            format_func=lambda value: {
                "bug": "Bug",
                "feature_request": "Feature Request",
                "usability": "Usability",
                "general": "General",
            }[value],
        )

        rating_option = st.selectbox(
            "Overall experience rating (optional)",
            options=["No rating", "1", "2", "3", "4", "5"],
        )

        comments = st.text_area(
            "Your feedback",
            max_chars=2000,
            height=150,
            placeholder="Tell us about your experience...",
        )

        submitted = st.form_submit_button(
            "Submit Feedback",
            type="primary",
        )

    if not submitted:
        return

    if not comments.strip():
        st.warning("Please enter your feedback before submitting.")
        return

    rating = (
        None
        if rating_option == "No rating"
        else int(rating_option)
    )

    try:
        manager.submit_feedback(
            authenticated_user_id=authenticated_user["user_id"],
            provider=authenticated_user["provider"],
            category=category,
            rating=rating,
            comments=comments,
        )

        # Set the success flag only after successful persistence.
        st.session_state["feedback_submission_complete"] = True

        st.success("Thank you. Your feedback has been submitted.")

    except Exception as exc:
        logger.error(
            "DOCMIND_FEEDBACK_SUBMISSION_FAILED exception_type=%s",
            type(exc).__name__,
        )

        st.error(
            "We could not submit your feedback. "
            "Please try again later."
        )