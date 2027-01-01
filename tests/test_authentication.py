
import hashlib
import unittest
from unittest.mock import patch

from authentication import (
    identify_provider,
    get_authenticated_user,
    clear_user_session_state,
)


class TestAuthentication(unittest.TestCase):

    GOOGLE_ISSUER = "https://accounts.google.com"

    MICROSOFT_TENANT_ID = (
        "12345678-1234-1234-1234-123456789abc"
    )

    MICROSOFT_ISSUER = (
        "https://login.microsoftonline.com/"
        f"{MICROSOFT_TENANT_ID}/v2.0"
    )

    def test_identifies_google_provider(self):
        self.assertEqual(
            identify_provider(self.GOOGLE_ISSUER),
            "google",
        )

    def test_identifies_microsoft_provider(self):
        self.assertEqual(
            identify_provider(self.MICROSOFT_ISSUER),
            "microsoft",
        )

    def test_rejects_unsupported_provider(self):
        self.assertIsNone(
            identify_provider("https://example.com")
        )

    def test_rejects_non_https_issuer(self):
        self.assertIsNone(
            identify_provider(
                "http://login.microsoftonline.com/"
                f"{self.MICROSOFT_TENANT_ID}/v2.0"
            )
        )

    def test_rejects_malformed_microsoft_tenant_id(self):
        self.assertIsNone(
            identify_provider(
                "https://login.microsoftonline.com/"
                "not-a-valid-tenant-id-123456789012/v2.0"
            )
        )

    def test_rejects_noncanonical_microsoft_tenant_id(self):
        self.assertIsNone(
            identify_provider(
                "https://login.microsoftonline.com/"
                "12345678123412341234123456789abc/v2.0"
            )
        )

    def test_rejects_microsoft_issuer_with_port(self):
        self.assertIsNone(
            identify_provider(
                "https://login.microsoftonline.com:443/"
                f"{self.MICROSOFT_TENANT_ID}/v2.0"
            )
        )

    def test_rejects_microsoft_issuer_with_query(self):
        self.assertIsNone(
            identify_provider(
                self.MICROSOFT_ISSUER + "?extra=value"
            )
        )

    def test_rejects_microsoft_issuer_with_fragment(self):
        self.assertIsNone(
            identify_provider(
                self.MICROSOFT_ISSUER + "#fragment"
            )
        )

    def test_rejects_microsoft_issuer_with_userinfo(self):
        self.assertIsNone(
            identify_provider(
                "https://attacker@login.microsoftonline.com/"
                f"{self.MICROSOFT_TENANT_ID}/v2.0"
            )
        )

    def test_rejects_missing_issuer(self):
        self.assertIsNone(identify_provider(None))

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_none_for_unauthenticated_user(self, mock_user):
        mock_user.update({
            "is_logged_in": False,
            "iss": self.GOOGLE_ISSUER,
            "sub": "google-user-123",
        })

        self.assertIsNone(get_authenticated_user())

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_none_for_missing_subject(self, mock_user):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
        })

        self.assertIsNone(get_authenticated_user())

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_none_for_empty_subject(self, mock_user):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
            "sub": "   ",
        })

        self.assertIsNone(get_authenticated_user())

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_none_for_non_string_subject(self, mock_user):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
            "sub": 12345,
        })

        self.assertIsNone(get_authenticated_user())

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_none_for_unsupported_authenticated_issuer(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": "https://example.com",
            "sub": "user-123",
        })

        self.assertIsNone(get_authenticated_user())

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_google_identity(self, mock_user):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
            "sub": "google-user-123",
            "email": "user@example.com",
            "name": "Test User",
        })

        identity = get_authenticated_user()

        expected_source = (
            f"{self.GOOGLE_ISSUER}|google-user-123"
        )

        expected_user_id = hashlib.sha256(
            expected_source.encode("utf-8")
        ).hexdigest()

        self.assertIsNotNone(identity)
        self.assertEqual(identity["provider"], "google")
        self.assertEqual(identity["user_id"], expected_user_id)
        self.assertEqual(identity["email"], "user@example.com")
        self.assertEqual(identity["name"], "Test User")
        self.assertEqual(identity["identity_issuer"], self.GOOGLE_ISSUER)
        self.assertEqual(identity["subject"], "google-user-123")

    @patch("authentication.st.user", new_callable=dict)
    def test_returns_microsoft_identity(self, mock_user):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.MICROSOFT_ISSUER,
            "sub": "microsoft-user-123",
            "email": "user@example.com",
            "name": "Test User",
        })

        identity = get_authenticated_user()

        expected_source = (
            f"microsoft|{self.MICROSOFT_TENANT_ID}"
            "|microsoft-user-123"
        )

        expected_user_id = hashlib.sha256(
            expected_source.encode("utf-8")
        ).hexdigest()

        self.assertIsNotNone(identity)
        self.assertEqual(identity["provider"], "microsoft")
        self.assertEqual(identity["tenant_id"], self.MICROSOFT_TENANT_ID)
        self.assertEqual(identity["subject"], "microsoft-user-123")
        self.assertEqual(identity["user_id"], expected_user_id)
        self.assertEqual(identity["email"], "user@example.com")
        self.assertEqual(identity["name"], "Test User")
        self.assertEqual(identity["identity_issuer"], self.MICROSOFT_ISSUER)

    @patch("authentication.st.user", new_callable=dict)
    def test_same_microsoft_identity_produces_same_user_id(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.MICROSOFT_ISSUER,
            "sub": "microsoft-user-123",
        })

        first = get_authenticated_user()
        second = get_authenticated_user()

        self.assertEqual(
            first["user_id"],
            second["user_id"],
        )

    @patch("authentication.st.user", new_callable=dict)
    def test_different_microsoft_subjects_produce_different_user_ids(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.MICROSOFT_ISSUER,
            "sub": "microsoft-user-123",
        })

        first = get_authenticated_user()

        mock_user["sub"] = "microsoft-user-456"
        second = get_authenticated_user()

        self.assertNotEqual(
            first["user_id"],
            second["user_id"],
        )

    @patch("authentication.st.user", new_callable=dict)
    def test_different_microsoft_tenants_produce_different_user_ids(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.MICROSOFT_ISSUER,
            "sub": "same-subject",
        })

        first = get_authenticated_user()

        second_tenant = (
            "87654321-4321-4321-4321-cba987654321"
        )

        mock_user["iss"] = (
            "https://login.microsoftonline.com/"
            f"{second_tenant}/v2.0"
        )

        second = get_authenticated_user()

        self.assertNotEqual(
            first["user_id"],
            second["user_id"],
        )

    @patch("authentication.st.user", new_callable=dict)
    def test_same_google_identity_produces_same_user_id(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
            "sub": "google-user-123",
        })

        first = get_authenticated_user()
        second = get_authenticated_user()

        self.assertEqual(
            first["user_id"],
            second["user_id"],
        )

    @patch("authentication.st.user", new_callable=dict)
    def test_different_google_subjects_produce_different_user_ids(
        self,
        mock_user,
    ):
        mock_user.update({
            "is_logged_in": True,
            "iss": self.GOOGLE_ISSUER,
            "sub": "google-user-123",
        })

        first = get_authenticated_user()

        mock_user["sub"] = "google-user-456"
        second = get_authenticated_user()

        self.assertNotEqual(
            first["user_id"],
            second["user_id"],
        )


class TestUserSessionCleanup(unittest.TestCase):

    def test_clears_user_specific_session_data(self):
        session_state = {
            "messages": [{"role": "user", "content": "secret"}],
            "document_messages": [
                {"role": "assistant", "content": "private"}
            ],
            "uploaded_document_hash": "document-hash",
            "uploaded_document_name": "private.pdf",
            "embedded_document_chunks": [
                {"text": "private content"}
            ],
            "document_last_activity_at": 12345.0,
            "uploader_key": 2,
            "document_uploader_2": "uploaded-file-state",
            "uploaded_document_owner_id": "user-a-id",
        }

        clear_user_session_state(session_state)

        self.assertEqual(session_state["messages"], [])
        self.assertEqual(session_state["document_messages"], [])
        self.assertIsNone(session_state["uploaded_document_hash"])
        self.assertIsNone(session_state["uploaded_document_name"])
        self.assertIsNone(session_state["embedded_document_chunks"])
        self.assertIsNone(
            session_state["uploaded_document_owner_id"]
        )
        self.assertIsNone(session_state["document_last_activity_at"])

    def test_removes_active_uploader_and_increments_key(self):
        session_state = {
            "uploader_key": 4,
            "document_uploader_4": "previous-upload",
        }

        clear_user_session_state(session_state)

        self.assertNotIn("document_uploader_4", session_state)
        self.assertEqual(session_state["uploader_key"], 5)

    def test_preserves_unrelated_session_state(self):
        session_state = {
            "messages": [{"role": "user", "content": "private"}],
            "uploader_key": 0,
            "theme_preference": "dark",
            "unrelated_setting": "preserve-me",
        }

        clear_user_session_state(session_state)

        self.assertEqual(session_state["theme_preference"], "dark")
        self.assertEqual(
            session_state["unrelated_setting"],
            "preserve-me",
        )


if __name__ == "__main__":
    unittest.main()
