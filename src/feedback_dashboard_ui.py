
"""Owner-only Streamlit dashboard for DOCMIND user feedback."""

import logging

import pandas as pd
import streamlit as st

from feedback_access import is_feedback_owner

logger = logging.getLogger("docmind.feedback")

FEEDBACK_STATUSES = [
    "new",
    "under_review",
    "resolved",
    "closed",
]

FEEDBACK_CATEGORIES = [
    "bug",
    "feature_request",
    "usability",
    "general",
]

def render_feedback_dashboard(manager, authenticated_user):
    """Render the feedback dashboard for authorized owners only."""

    if not isinstance(authenticated_user, dict):
        return

    user_id = authenticated_user.get("user_id")

    # Enforce owner authorization before retrieving feedback.
    if not is_feedback_owner(user_id):
        return

    st.subheader("DOCMIND Feedback Dashboard")

    st.caption(
        "Review user feedback, identify improvement opportunities, "
        "and track resolution progress."
    )

    status_filter = st.selectbox(
        "Filter by status",
        options=["all"] + FEEDBACK_STATUSES,
        format_func=lambda value: (
            "All statuses"
            if value == "all"
            else value.replace("_", " ").title()
        ),
        key="feedback_dashboard_status_filter",
    )

    category_filter = st.selectbox(
        "Filter by category",
        options=["all"] + FEEDBACK_CATEGORIES,
        format_func=lambda value: (
            "All categories"
            if value == "all"
            else value.replace("_", " ").title()
        ),
        key="feedback_dashboard_category_filter",
    )

    try:
        feedback_items = manager.list_feedback(
            authenticated_user_id=user_id,
            status=None if status_filter == "all" else status_filter,
            limit=500,
            offset=0,
        )

    except Exception as exc:
        logger.error(
            "DOCMIND_FEEDBACK_DASHBOARD_LOAD_FAILED exception_type=%s",
            type(exc).__name__,
        )

        st.error(
            "We could not load feedback. Please try again later."
        )
        return

    if category_filter != "all":
        feedback_items = [
            item
            for item in feedback_items
            if item.get("category") == category_filter
        ]

    if not feedback_items:
        st.info("No feedback submissions match the selected filters.")
        return

    st.metric("Feedback submissions", len(feedback_items))

    display_items = [
        {
            "Feedback ID": item["feedback_id"],
            "Category": item["category"].replace("_", " ").title(),
            "Rating": item["rating"] if item["rating"] is not None else "Not rated",
            "Comments": item["comments"],
            "Status": item["status"].replace("_", " ").title(),
            "Submitted": item["created_at"],
        }
        for item in feedback_items
    ]

    st.dataframe(
        pd.DataFrame(display_items),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.subheader("Update Feedback Status")

    feedback_by_id = {
        str(item["feedback_id"]): item
        for item in feedback_items
    }

    selected_feedback_id = st.selectbox(
        "Select feedback submission",
        options=list(feedback_by_id.keys()),
        key="feedback_dashboard_selected_id",
    )

    selected_feedback = feedback_by_id[selected_feedback_id]

    st.caption(
        f"Category: {selected_feedback['category'].replace('_', ' ').title()}"
    )

    st.write(selected_feedback["comments"])

    current_status = selected_feedback["status"]

    new_status = st.selectbox(
        "New status",
        options=FEEDBACK_STATUSES,
        index=FEEDBACK_STATUSES.index(current_status),
        format_func=lambda value: value.replace("_", " ").title(),
        key="feedback_dashboard_new_status",
    )

    if st.button(
        "Update Feedback Status",
        type="primary",
        key="feedback_dashboard_update_status",
        disabled=new_status == current_status,
    ):
        try:
            manager.update_feedback_status(
                authenticated_user_id=user_id,
                feedback_id=selected_feedback["feedback_id"],
                status=new_status,
            )

            st.success("Feedback status updated successfully.")
            st.rerun()

        except Exception as exc:
            logger.error(
                "DOCMIND_FEEDBACK_STATUS_UPDATE_FAILED exception_type=%s",
                type(exc).__name__,
            )

            st.error(
                "We could not update the feedback status. "
                "Please try again later."
            )