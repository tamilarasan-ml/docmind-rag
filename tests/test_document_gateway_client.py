
import unittest
from unittest.mock import Mock, patch

from document_gateway_client import (
    DocumentGatewayClient,
    DocumentGatewayError,
)


class TestDocumentGatewayClient(unittest.TestCase):

    def setUp(self):
        self.user = {
            "user_id": "test-user-id",
            "provider": "google",
            "identity_issuer": "https://accounts.google.com",
            "subject": "google-user-123",
        }

        self.client = DocumentGatewayClient.__new__(
            DocumentGatewayClient
        )
        self.client.authenticated_user = self.user
        self.client.base_url = "https://example.azurewebsites.net/api"

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_request_uses_server_signed_assertion(
        self, mock_sign, mock_request
    ):
        mock_sign.return_value = "signed-test-token"

        response = Mock()
        response.content = b'{"documents": []}'
        response.json.return_value = {"documents": []}
        response.raise_for_status.return_value = None
        mock_request.return_value = response

        result = self.client.list_documents()

        self.assertEqual(result, [])
        self.assertEqual(
            mock_request.call_args.kwargs["method"],
            "GET",
        )
        self.assertEqual(
            mock_request.call_args.kwargs["url"],
            "https://example.azurewebsites.net/api/documents",
        )

        self.assertEqual(
            mock_request.call_args.kwargs["headers"][
                "Authorization"
            ],
            "Bearer signed-test-token",
        )

        mock_sign.assert_called_once_with(
            provider="google",
            identity_issuer="https://accounts.google.com",
            subject="google-user-123",
        )

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_each_request_creates_a_fresh_assertion(
        self, mock_sign, mock_request
    ):
        mock_sign.return_value = "signed-test-token"

        response = Mock()
        response.content = b'{"documents": []}'
        response.json.return_value = {"documents": []}
        response.raise_for_status.return_value = None
        mock_request.return_value = response

        self.client.list_documents()
        self.client.list_documents()

        self.assertEqual(mock_sign.call_count, 2)

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_list_documents_rejects_invalid_response(
        self, mock_sign, mock_request
    ):
        mock_sign.return_value = "signed-test-token"

        response = Mock()
        response.content = b'{"unexpected": []}'
        response.json.return_value = {"unexpected": []}
        response.raise_for_status.return_value = None
        mock_request.return_value = response

        with self.assertRaises(DocumentGatewayError):
            self.client.list_documents()

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_upload_sends_pdf_as_multipart(
        self, mock_sign, mock_request
    ):
        mock_sign.return_value = "signed-test-token"

        response = Mock()
        response.content = b'{"document": {}}'
        response.json.return_value = {"document": {}}
        response.raise_for_status.return_value = None
        mock_request.return_value = response

        self.client.upload_document("sample.pdf", b"%PDF-test")

        kwargs = mock_request.call_args.kwargs

        self.assertEqual(kwargs["method"], "POST")
        self.assertEqual(
            kwargs["files"]["file"],
            ("sample.pdf", b"%PDF-test", "application/pdf"),
        )

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_document_id_is_url_encoded(
        self, mock_sign, mock_request
    ):
        mock_sign.return_value = "signed-test-token"

        response = Mock()
        response.content = b'{}'
        response.json.return_value = {}
        response.raise_for_status.return_value = None
        mock_request.return_value = response

        self.client.open_document("document/id")

        self.assertIn(
            "/documents/document%2Fid",
            mock_request.call_args.kwargs["url"],
        )

    @patch("document_gateway_client.requests.request")
    @patch("document_gateway_client.create_gateway_assertion")
    def test_http_failure_raises_safe_gateway_error(
        self, mock_sign, mock_request
    ):
        import requests

        mock_sign.return_value = "signed-test-token"
        mock_request.side_effect = requests.ConnectionError(
            "internal connection details"
        )

        with self.assertRaises(DocumentGatewayError) as context:
            self.client.list_documents()

        self.assertEqual(
            str(context.exception),
            "The document gateway request failed.",
        )
        self.assertNotIn(
            "internal connection details",
            str(context.exception),
        )

    @patch.dict(
        "os.environ",
        {"DOCMIND_DOCUMENT_GATEWAY_URL": "https://example.azurewebsites.net"},
    )
    def test_client_accepts_valid_https_url(self):
        client = DocumentGatewayClient(self.user)

        self.assertEqual(
            client.base_url,
            "https://example.azurewebsites.net/api",
        )

    @patch.dict(
        "os.environ",
        {"DOCMIND_DOCUMENT_GATEWAY_URL": "http://example.azurewebsites.net"},
    )
    def test_client_rejects_http_url(self):
        with self.assertRaises(DocumentGatewayError):
            DocumentGatewayClient(self.user)

    @patch.dict(
        "os.environ",
        {"DOCMIND_DOCUMENT_GATEWAY_URL": "https://user:pass@example.com"},
    )
    def test_client_rejects_embedded_credentials(self):
        with self.assertRaises(DocumentGatewayError):
            DocumentGatewayClient(self.user)

    @patch.dict(
        "os.environ",
        {"DOCMIND_DOCUMENT_GATEWAY_URL": "https://example.com?token=secret"},
    )
    def test_client_rejects_query_string(self):
        with self.assertRaises(DocumentGatewayError):
            DocumentGatewayClient(self.user)

if __name__ == "__main__":
    unittest.main()
