
"""Authenticated HTTP client for the DOCMIND document gateway."""

import os
from urllib.parse import quote, urlparse

import requests

from document_gateway_signer import create_gateway_assertion


DEFAULT_TIMEOUT = (5, 60)


class DocumentGatewayError(RuntimeError):
    """Raised when a document gateway request fails."""


class DocumentGatewayClient:
    """Server-side client for authenticated document gateway operations."""

    def __init__(self, authenticated_user):
        self.authenticated_user = authenticated_user

        base_url = os.environ.get(
            "DOCMIND_DOCUMENT_GATEWAY_URL", ""
        ).strip().rstrip("/")

        if not base_url:
            raise DocumentGatewayError(
                "Document gateway URL is not configured."
            )

        parsed_url = urlparse(base_url)

        if (
            parsed_url.scheme != "https"
            or not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
            or parsed_url.query
            or parsed_url.fragment
        ):
            raise DocumentGatewayError(
                "A valid HTTPS document gateway URL is required."
            )

        self.base_url = base_url + "/api"

    def _request(self, method, path, **kwargs):
        """Send a request with a fresh, short-lived identity assertion."""

        try:
            token = create_gateway_assertion(
                provider=self.authenticated_user["provider"],
                identity_issuer=self.authenticated_user["identity_issuer"],
                subject=self.authenticated_user["subject"],
            )

            headers = dict(kwargs.pop("headers", {}))
            headers["Authorization"] = f"Bearer {token}"

            response = requests.request(
                method=method,
                url=f"{self.base_url}/{path.lstrip('/')}",
                headers=headers,
                timeout=DEFAULT_TIMEOUT,
                **kwargs,
            )

            response.raise_for_status()

            if not response.content:
                return {}

            return response.json()

        except requests.RequestException as exc:
            raise DocumentGatewayError(
                "The document gateway request failed."
            ) from exc
        except (KeyError, ValueError) as exc:
            raise DocumentGatewayError(
                "The document gateway response or identity is invalid."
            ) from exc

    def list_documents(self):
        response = self._request("GET", "documents")

        if (
            not isinstance(response, dict)
            or not isinstance(response.get("documents"), list)
        ):
            raise DocumentGatewayError(
                "The document gateway returned an invalid document listing."
            )

        return response["documents"]

    def upload_document(self, filename, pdf_bytes):
        return self._request(
            "POST",
            "documents",
            files={
                "file": (
                    filename,
                    pdf_bytes,
                    "application/pdf",
                )
            },
        )

    def open_document(self, document_id):
        return self._request(
            "GET",
            f"documents/{quote(str(document_id), safe='')}",
        )

    def chat_document(self, document_id, question):
        return self._request(
            "POST",
            f"documents/{quote(str(document_id), safe='')}/chat",
            json={"question": question},
        )

    def delete_document(self, document_id):
        return self._request(
            "DELETE",
            f"documents/{quote(str(document_id), safe='')}",
        )

    def retry_document(self, document_id):
        return self._request(
            "POST",
            f"documents/{quote(str(document_id), safe='')}/retry",
        )
