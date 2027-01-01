
import json
import logging
import azure.functions as func

from gateway_auth import (
    GatewayAuthenticationError,
    authenticate_request,
)
from document_service_provider import create_document_service

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

def response(payload, status_code=200):
    return func.HttpResponse(
        json.dumps(payload, default=str),
        status_code=status_code,
        mimetype="application/json",
    )


def list_documents_handler(req, service_factory=create_document_service):
    service = None

    try:
        identity = authenticate_request(req)
        service = service_factory()
        documents = service.list_documents(identity["user_id"])

        return response({"documents": documents or []})

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except Exception:
        logger.exception("Failed to list documents.")
        return response({"error": "Unable to retrieve documents."}, 500)

    finally:
        if service is not None:
            close_service_safely(service)


def open_document_handler(
    req,
    document_id,
    service_factory=create_document_service,
):
    service = None

    try:
        identity = authenticate_request(req)
        service = service_factory()

        result = service.open_document(
            document_id=document_id,
            owner_user_id=identity["user_id"],
        )

        if result is None:
            return response({"error": "Document not found."}, 404)

        # Never expose embedded chunks to the Streamlit client.
        return response({
            "document": result["document"],
            "conversation": result["conversation"],
            "messages": result["messages"] or [],
        })

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except ValueError:
        return response(
            {"error": "The document is not available to open."},
            400,
        )

    except Exception:
        logger.exception("Failed to open document.")
        return response(
            {"error": "Unable to open the document."},
            500,
        )

    finally:
        if service is not None:
            close_service_safely(service)


def chat_document_handler(
    req,
    document_id,
    service_factory=create_document_service,
):
    service = None

    try:
        identity = authenticate_request(req)

        try:
            payload = req.get_json()
        except (ValueError, TypeError):
            return response(
                {"error": "A valid JSON request is required."},
                400,
            )

        question = (
            payload.get("question")
            if isinstance(payload, dict)
            else None
        )

        if not isinstance(question, str) or not question.strip():
            return response({"error": "A question is required."}, 400)

        question = question.strip()

        if len(question) > 10000:
            return response({"error": "The question is too long."}, 400)

        service = service_factory()

        opened = service.open_document(
            document_id=document_id,
            owner_user_id=identity["user_id"],
        )

        if opened is None:
            return response({"error": "Document not found."}, 404)

        result = service.answer_and_save(
            conversation_id=opened["conversation"]["conversation_id"],
            owner_user_id=identity["user_id"],
            question=question,
            embedded_chunks=opened["chunks"],
        )

        return response({
            "answer": result["answer"],
            "sources": result.get("sources") or [],
            "user_message": result["user_message"],
            "assistant_message": result["assistant_message"],
        })

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except ValueError:
        return response(
            {"error": "The document or question is not valid."},
            400,
        )

    except Exception:
        logger.exception("Failed to process document question.")
        return response(
            {"error": "Unable to process the document question."},
            500,
        )

    finally:
        if service is not None:
            close_service_safely(service)

def delete_document_handler(
    req,
    document_id,
    service_factory=create_document_service,
):
    service = None

    try:
        identity = authenticate_request(req)
        service = service_factory()

        deleted = service.delete_document(
            document_id=document_id,
            owner_user_id=identity["user_id"],
        )

        if not deleted:
            return response({"error": "Document not found."}, 404)

        return response({
            "deleted": True,
            "document_id": document_id,
        })

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except Exception:
        logger.exception("Failed to delete document.")
        return response(
            {"error": "Unable to delete the document."},
            500,
        )

    finally:
        if service is not None:
            close_service_safely(service)


def retry_document_handler(
    req,
    document_id,
    service_factory=create_document_service,
):
    service = None

    try:
        identity = authenticate_request(req)
        service = service_factory()

        result = service.retry_document(
            document_id=document_id,
            owner_user_id=identity["user_id"],
        )

        if result is None:
            return response({"error": "Document not found."}, 404)

        return response({
            "document": result["document"],
            "conversation": result["conversation"],
            "chunk_count": result["chunk_count"],
        })

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except ValueError:
        logger.exception("Failed to retry document processing.")
        return response(
            {"error": "The document cannot be retried."},
            400,
        )

    except Exception:
        return response(
            {"error": "Unable to retry document processing."},
            500,
        )

    finally:
        if service is not None:
            close_service_safely(service)


def upload_document_handler(req, service_factory=create_document_service):
    service = None

    try:
        identity = authenticate_request(req)

        uploaded_file = req.files.get("file")

        if uploaded_file is None:
            return response({"error": "A PDF file is required."}, 400)

        filename = uploaded_file.filename or ""

        if not filename.lower().endswith(".pdf"):
            return response({"error": "Only PDF files are supported."}, 400)

        pdf_bytes = uploaded_file.read(MAX_UPLOAD_BYTES + 1)

        if len(pdf_bytes) > MAX_UPLOAD_BYTES:
            return response(
                {"error": "PDF file exceeds the 10 MB upload limit."},
                413,
            )

        if not pdf_bytes or not pdf_bytes.startswith(b"%PDF-"):
            return response(
                {"error": "The uploaded file is not a valid PDF."},
                400,
            )

        service = service_factory()

        result = service.upload_document(
            owner_user_id=identity["user_id"],
            filename=filename,
            pdf_bytes=pdf_bytes,
        )

        return response({
            "document": result["document"],
            "conversation": result["conversation"],
            "chunk_count": result["chunk_count"],
        }, 201)

    except GatewayAuthenticationError:
        return response({"error": "Unauthorized"}, 401)

    except Exception:
        logger.exception("Failed to upload document.")
        return response({"error": "Unable to upload the document."}, 500)

    finally:
        if service is not None:
            close_service_safely(service)

def register_routes(app: func.FunctionApp) -> None:

    @app.route(route="documents/me", methods=["GET"])
    def get_current_identity(req: func.HttpRequest) -> func.HttpResponse:
        try:
            identity = authenticate_request(req)
            return response({
                "authenticated": True,
                "provider": identity["provider"],
                "user_id": identity["user_id"],
            })
        except GatewayAuthenticationError:
            return response({"error": "Unauthorized"}, 401)

    @app.route(route="documents", methods=["GET"])
    def list_documents(req: func.HttpRequest) -> func.HttpResponse:
        return list_documents_handler(req)

    @app.route(route="documents", methods=["POST"])
    def upload_document(req: func.HttpRequest) -> func.HttpResponse:
        return upload_document_handler(req)

    @app.route(route="documents/{document_id}", methods=["GET"])
    def open_document(req: func.HttpRequest) -> func.HttpResponse:
        return open_document_handler(
            req,
            req.route_params.get("document_id"),
        )

    @app.route(
        route="documents/{document_id}",
        methods=["DELETE"],
    )
    def delete_document(req: func.HttpRequest) -> func.HttpResponse:
        return delete_document_handler(
            req,
            req.route_params.get("document_id"),
        )

    @app.route(
        route="documents/{document_id}/chat",
        methods=["POST"],
    )
    def chat_document(req: func.HttpRequest) -> func.HttpResponse:
        return chat_document_handler(
            req,
            req.route_params.get("document_id"),
        )

    @app.route(
        route="documents/{document_id}/retry",
        methods=["POST"],
    )
    def retry_document(req: func.HttpRequest) -> func.HttpResponse:
        return retry_document_handler(
            req,
            req.route_params.get("document_id"),
        )

logger = logging.getLogger(__name__)


def close_service_safely(service):
    if service is None:
        return

    try:
        service.close()
    except Exception:
        logger.exception(
            "Document service cleanup failed."
        )