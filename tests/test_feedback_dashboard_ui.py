
import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

TEST_USER_ID = "a" * 64
NON_OWNER_ID = "b" * 64

TEST_SCRIPT = '''
import streamlit as st
import feedback_dashboard_ui

class FakeFeedbackManager:

    def list_feedback(self, **kwargs):
        st.session_state["dashboard_list_calls"].append(kwargs)

        if st.session_state.get("dashboard_load_error", False):
            raise RuntimeError("Sensitive database connection details")

        if st.session_state.get("dashboard_empty", False):
            return []

        items = st.session_state["dashboard_feedback"]

        status = kwargs.get("status")
        if status:
            items = [
                item for item in items
                if item["status"] == status
            ]

        return items

    def update_feedback_status(self, **kwargs):
        st.session_state["dashboard_update_calls"].append(kwargs)

        if st.session_state.get("dashboard_update_error", False):
            raise RuntimeError("Sensitive database connection details")

        return {
            "feedback_id": kwargs["feedback_id"],
            "status": kwargs["status"],
        }

st.session_state.setdefault("dashboard_list_calls", [])
st.session_state.setdefault("dashboard_update_calls", [])
st.session_state.setdefault("dashboard_load_error", False)
st.session_state.setdefault("dashboard_update_error", False)
st.session_state.setdefault("dashboard_empty", False)

st.session_state.setdefault(
    "dashboard_feedback",
    [
        {
            "feedback_id": 101,
            "user_id": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "provider": "google",
            "category": "bug",
            "rating": 2,
            "comments": "PDF upload failed during processing.",
            "status": "new",
            "created_at": "2026-12-26",
            "updated_at": "2026-12-26",
        },
        {
            "feedback_id": 102,
            "user_id": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            "provider": "microsoft",
            "category": "feature_request",
            "rating": 5,
            "comments": "Please add document comparison.",
            "status": "under_review",
            "created_at": "2026-12-25",
            "updated_at": "2026-12-25",
        },
    ],
)

authenticated_user = {
    "user_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "provider": "google",
}

manager = FakeFeedbackManager()

feedback_dashboard_ui.render_feedback_dashboard(
    manager,
    authenticated_user,
)
'''

NON_OWNER_SCRIPT = TEST_SCRIPT.replace(
    TEST_USER_ID,
    NON_OWNER_ID,
)

class TestFeedbackDashboardUI(unittest.TestCase):

    def setUp(self):
        self.owner_environment = patch.dict(
            os.environ,
            {"DOCMIND_FEEDBACK_OWNER_IDS": TEST_USER_ID},
        )
        self.owner_environment.start()
        self.addCleanup(self.owner_environment.stop)

    def test_owner_can_view_feedback_dashboard(self):
        dashboard_app = AppTest.from_string(
            TEST_SCRIPT
        ).run(timeout=10)

        self.assertTrue(dashboard_app.subheader)
        self.assertEqual(len(dashboard_app.selectbox), 4)

        self.assertEqual(
            len(dashboard_app.session_state["dashboard_list_calls"]),
            1,
        )

        self.assertTrue(dashboard_app.metric)

    def test_non_owner_cannot_view_or_retrieve_feedback(self):
        dashboard_app = AppTest.from_string(
            NON_OWNER_SCRIPT
        ).run(timeout=10)

        self.assertEqual(
            len(dashboard_app.session_state["dashboard_list_calls"]),
            0,
        )
        self.assertEqual(len(dashboard_app.selectbox), 0)
        self.assertEqual(len(dashboard_app.metric), 0)

    def test_empty_feedback_displays_information_message(self):
        script = TEST_SCRIPT.replace(
            'st.session_state.setdefault("dashboard_empty", False)',
            'st.session_state["dashboard_empty"] = True',
        )

        dashboard_app = AppTest.from_string(
            script
        ).run(timeout=10)

        self.assertEqual(len(dashboard_app.info), 1)
        self.assertEqual(
            dashboard_app.info[0].value,
            "No feedback submissions match the selected filters.",
        )

    def test_dashboard_load_error_shows_safe_message(self):
        script = TEST_SCRIPT.replace(
            'st.session_state.setdefault("dashboard_load_error", False)',
            'st.session_state["dashboard_load_error"] = True',
        )

        dashboard_app = AppTest.from_string(
            script
        ).run(timeout=10)

        self.assertEqual(len(dashboard_app.error), 1)

        self.assertNotIn(
            "Sensitive database connection details",
            str(dashboard_app.error),
        )
    def test_status_update_is_submitted(self):
        dashboard_app = AppTest.from_string(
            TEST_SCRIPT
        ).run(timeout=10)

        # Select a different status.
        dashboard_app.selectbox[3].select("resolved")

        # Rerun so Streamlit recalculates the button's disabled state.
        dashboard_app.run(timeout=10)

        # Confirm the update button is enabled.
        self.assertFalse(dashboard_app.button[0].disabled)

        # Submit the status update.
        dashboard_app.button[0].click().run(timeout=10)

        calls = dashboard_app.session_state[
            "dashboard_update_calls"
        ]

        self.assertEqual(len(calls), 1)

        self.assertEqual(
            calls[0],
            {
                "authenticated_user_id": TEST_USER_ID,
                "feedback_id": 101,
                "status": "resolved",
            },
        )
if __name__ == "__main__":
    unittest.main()