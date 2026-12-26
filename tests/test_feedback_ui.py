
import unittest

from streamlit.testing.v1 import AppTest

TEST_USER_ID = "a" * 64

TEST_SCRIPT = '''
import streamlit as st
import feedback_ui

class FakeFeedbackManager:
    def submit_feedback(self, **kwargs):
        if st.session_state.get("feedback_test_raise_error", False):
            raise RuntimeError("Sensitive database connection details")

        st.session_state["feedback_test_calls"].append(kwargs)

st.session_state.setdefault("feedback_test_calls", [])
st.session_state.setdefault("feedback_test_raise_error", False)

authenticated_user = {
    "user_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "provider": "google",
}

manager = FakeFeedbackManager()

feedback_ui.render_feedback_submission(
    manager,
    authenticated_user,
)
'''

class TestFeedbackUI(unittest.TestCase):

    def setUp(self):
        self.app = AppTest.from_string(TEST_SCRIPT).run()

    def test_form_renders_all_categories(self):
        self.assertEqual(len(self.app.selectbox), 2)

        self.assertEqual(
            self.app.selectbox[0].options,
            ["Bug", "Feature Request", "Usability", "General"],
        )

        self.assertEqual(len(self.app.text_area), 1)
        self.assertEqual(len(self.app.button), 1)

    def test_valid_feedback_is_submitted(self):
        self.app.selectbox[0].select("feature_request")
        self.app.selectbox[1].select("5")

        self.app.text_area[0].set_value(
            "Please add document comparison."
        )

        self.app.button[0].click().run()

        calls = self.app.session_state["feedback_test_calls"]

        self.assertEqual(len(calls), 1)

        self.assertEqual(
            calls[0],
            {
                "authenticated_user_id": TEST_USER_ID,
                "provider": "google",
                "category": "feature_request",
                "rating": 5,
                "comments": "Please add document comparison.",
            },
        )

        self.assertTrue(self.app.success)

        self.assertTrue(
            self.app.session_state["feedback_submission_complete"]
        )

    def test_optional_rating_is_submitted_as_none(self):
        self.app.text_area[0].set_value(
            "The application is useful."
        )

        self.app.button[0].click().run()

        calls = self.app.session_state["feedback_test_calls"]

        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["rating"])
        self.assertEqual(calls[0]["category"], "bug")

    def test_empty_comments_are_rejected(self):
        self.app.button[0].click().run()

        self.assertEqual(
            self.app.session_state["feedback_test_calls"],
            [],
        )

        self.assertTrue(self.app.warning)

        self.assertFalse(
            self.app.session_state.get(
                "feedback_submission_complete",
                False,
            )
        )

    def test_manager_error_shows_safe_message(self):
        self.app.session_state["feedback_test_raise_error"] = True

        self.app.text_area[0].set_value(
            "Feedback submission test."
        )

        self.app.button[0].click().run()

        self.assertTrue(self.app.error)

        self.assertNotIn(
            "Sensitive database connection details",
            str(self.app.error),
        )

        self.assertFalse(
            self.app.session_state.get(
                "feedback_submission_complete",
                False,
            )
        )

    def test_success_state_prevents_duplicate_submission(self):
        self.app.text_area[0].set_value(
            "Feedback duplicate prevention test."
        )

        self.app.button[0].click().run()

        self.assertEqual(
            len(self.app.session_state["feedback_test_calls"]),
            1,
        )

        self.assertTrue(
            self.app.session_state["feedback_submission_complete"]
        )

        # Simulate another Streamlit rerun.
        self.app.run()

        # The existing submission must not be repeated.
        self.assertEqual(
            len(self.app.session_state["feedback_test_calls"]),
            1,
        )

        self.assertTrue(
            self.app.session_state["feedback_submission_complete"]
        )

    def test_success_state_displays_confirmation(self):
        self.app.text_area[0].set_value(
            "Feedback confirmation test."
        )

        self.app.button[0].click().run()

        self.assertTrue(
            self.app.session_state["feedback_submission_complete"]
        )

        # Run the application again to exercise the success-state branch.
        self.app.run()

        self.assertEqual(
            len(self.app.session_state["feedback_test_calls"]),
            1,
        )

        self.assertTrue(
            self.app.session_state["feedback_submission_complete"]
        )

        self.assertTrue(self.app.success)

if __name__ == "__main__":
    unittest.main()