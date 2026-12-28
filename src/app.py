
import streamlit as st
import authentication
import os
import subprocess
import hashlib
import logging

from document_upload import validate_pdf_upload
from document_processor import process_uploaded_pdf
from document_embeddings import embed_document_chunks
from document_security import prepare_safe_evidence
from document_chat import answer_uploaded_document
from session_expiry import (
    mark_document_activity,
    expire_document_session,
)
from document_service_factory import (
    create_document_library_service,
    resolve_document_service_config,
)

# ---------------------------------------------------------
# Application diagnostics
# ---------------------------------------------------------

logger = logging.getLogger("docmind.diagnostics")



def log_app_exception(event, exc):
    """
    Log safe application error metadata without exposing
    raw exception details or sensitive information.
    """

    if os.getenv("DOCMIND_DIAGNOSTICS", "").lower() == "true":

        exception_hash = hashlib.sha256(
            str(exc).encode("utf-8")
        ).hexdigest()[:12]

        status_code = getattr(exc, "status_code", None)
        error_code = getattr(exc, "code", None)
        param = getattr(exc, "param", None)
        request_id = getattr(exc, "request_id", None)

        logger.error(
            "DOCMIND_APP_ERROR event=%s "
            "exception_type=%s status_code=%s "
            "error_code=%s param=%s request_id=%s "
            "exception_hash=%s",
            event,
            type(exc).__name__,
            status_code,
            error_code,
            param,
            request_id,
            exception_hash,
        )

@st.cache_resource
def get_document_library_service():
    """Create and cache persistent document-management services."""

    config = resolve_document_service_config(
        secrets=st.secrets,
        environ=os.environ,
    )

    return create_document_library_service(config)

# ---------------------------------------------------------
# Streamlit configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="DocMind RAG",
    page_icon="📄",
)

# ---------------------------------------------------------
# Authentication gate
# ---------------------------------------------------------

authenticated_user = authentication.get_authenticated_user()

if authenticated_user is None:
    authentication.render_login_page()
    st.stop()

# Bind this Streamlit session to one authenticated identity.
current_user_id = authenticated_user["user_id"]

previous_user_id = st.session_state.get("authenticated_user_id")

if previous_user_id is not None and previous_user_id != current_user_id:
    authentication.clear_user_session_state(st.session_state)

if previous_user_id != current_user_id:
    st.session_state["authenticated_user_id"] = current_user_id

with st.sidebar:
    st.caption(
        "Signed in as: "
        + (
            authenticated_user.get("email")
            or authenticated_user["provider"]
        )
    )

if st.button("Sign out", key="logout_button"):
    authentication.clear_user_session_state(st.session_state)
    st.session_state.pop("authenticated_user_id", None)

    st.logout()
    st.stop()


st.title("📄 DocMind — Ask Your Document")

st.caption(
    "RAG-powered document Q&A using Azure OpenAI "
    "and Azure AI Search."
)


# ---------------------------------------------------------
# Deployment information
# ---------------------------------------------------------

def get_deployment_commit():

    commit = os.getenv("GITHUB_SHA")

    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()

        except Exception:
            commit = "unavailable"

    return commit


deployment_commit = get_deployment_commit()

st.caption(
    f"Deployment Commit: `{deployment_commit}`"
)


# ---------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "document_messages" not in st.session_state:
    st.session_state.document_messages = []

if "uploaded_document_hash" not in st.session_state:
    st.session_state.uploaded_document_hash = None

if "uploaded_document_name" not in st.session_state:
    st.session_state.uploaded_document_name = None

if "embedded_document_chunks" not in st.session_state:
    st.session_state.embedded_document_chunks = None

if "uploaded_document_owner_id" not in st.session_state:
    st.session_state.uploaded_document_owner_id = None

if "active_document_id" not in st.session_state:
    st.session_state.active_document_id = None

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None


# ---------------------------------------------------------
# Application mode selection
# ---------------------------------------------------------

# PDF upload remains disabled by default until security approval.
pdf_upload_enabled = (
    os.getenv("DOCMIND_ENABLE_PDF_UPLOAD", "").lower() == "true"
)

available_modes = [
    "Existing Knowledge Base",
    "Feedback",
]

if pdf_upload_enabled:
    available_modes.append("Upload a PDF")

mode = st.radio(
    "Choose your document source",
    available_modes,
    horizontal=True,
    key="document_source_mode",
)

# Check uploaded-document expiry on every application rerun,
# regardless of the selected application mode.
if expire_document_session(st.session_state):
    st.warning(
        "Your uploaded-document session expired after "
        "30 minutes of inactivity. Please upload the PDF again."
    )

# ---------------------------------------------------------
# Private document ownership validation
# ---------------------------------------------------------

has_private_document_state = any(
    (
        st.session_state.get("embedded_document_chunks"),
        st.session_state.get("uploaded_document_hash"),
        st.session_state.get("uploaded_document_name"),
        st.session_state.get("document_messages"),
    )
)

if has_private_document_state:
    document_owner_id = st.session_state.get(
        "uploaded_document_owner_id"
    )

    if document_owner_id != current_user_id:

        logger.warning(
            "UPLOADED_DOCUMENT_OWNERSHIP_MISMATCH"
        )

        uploader_key = st.session_state.get(
            "uploader_key", 0
        )

        st.session_state.pop(
            f"document_uploader_{uploader_key}",
            None,
        )

        st.session_state.embedded_document_chunks = None
        st.session_state.uploaded_document_owner_id = None
        st.session_state.uploaded_document_hash = None
        st.session_state.uploaded_document_name = None
        st.session_state.document_messages = []
        st.session_state.document_last_activity_at = None
        st.session_state.uploader_key = uploader_key + 1
        st.session_state.active_document_id = None
        st.session_state.active_conversation_id = None

        st.error(
            "Access to this uploaded document was denied. "
            "Please upload your document again."
        )

        st.rerun()


# =========================================================
# MODE 1 — EXISTING KNOWLEDGE BASE
# =========================================================

if mode == "Existing Knowledge Base":

    st.subheader("Ask the existing knowledge base")

    for msg in st.session_state.messages:

        with st.chat_message(msg["role"]):

            st.write(msg["content"])

            if "sources" in msg:

                with st.expander("Sources"):

                    for chunk in msg["sources"]:

                        st.markdown(
                            f"**Page {chunk['page']}:** "
                            f"{chunk['text'][:200]}..."
                        )

    question = st.chat_input(
        "Ask a question about the knowledge base..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Searching knowledge base and generating answer..."
            ):

                try:

                    # Lazy import to avoid initializing Azure Search
                    # when the user selects uploaded-document mode.

                    from chat import answer_question

                    answer, chunks = answer_question(question)

                    st.write(answer)

                    with st.expander("Sources"):

                        for chunk in chunks:

                            st.markdown(
                                f"**Page {chunk['page']}:** "
                                f"{chunk['text'][:200]}..."
                            )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": chunks,
                        }
                    )

                except Exception as exc:

                    log_app_exception(
                        "knowledge_base_answer",
                        exc,
                    )

                    st.error(
                        "Unable to generate an answer. "
                        "Please try again later."
                    )


# =========================================================
# MODE 2 — UPLOAD A PDF
# =========================================================

elif mode == "Upload a PDF":

    st.subheader("Upload your own PDF")

    st.caption(
        "Upload a text-based PDF and ask questions "
        "using document-specific retrieval."
    )
    # -------------------------------------------------
    # Persistent Document Library
    # -------------------------------------------------

    persistent_documents_enabled = (
        pdf_upload_enabled
        and os.getenv(
            "DOCMIND_ENABLE_PERSISTENT_DOCUMENTS",
            "",
        ).lower() == "true"
    )

    if persistent_documents_enabled:

        st.subheader("Previously Uploaded Documents")

        try:

            document_service = get_document_library_service()

            saved_documents = document_service.list_documents(
                current_user_id
            )

            ready_documents = {
                str(document["document_id"]): document
                for document in saved_documents
                if document.get("status") == "ready"
            }

            other_documents = [
                document
                for document in saved_documents
                if document.get("status") != "ready"
            ]

            if not saved_documents:
                st.info(
                    "You have not uploaded any documents yet."
                )

            else:

                for document in other_documents:

                    st.caption(
                        f"{document['filename']} — "
                        f"{document['status'].capitalize()}"
                    )

                if ready_documents:

                    selected_library_document_id = st.selectbox(
                        "Select a saved document",
                        options=[
                            "",
                            *ready_documents.keys(),
                        ],
                        format_func=lambda document_id: (
                            "Choose a document..."
                            if not document_id
                            else ready_documents[document_id]["filename"]
                        ),
                        key="selected_library_document_id",
                    )

                    if selected_library_document_id:

                        selected_document = ready_documents[
                            selected_library_document_id
                        ]

                        st.caption(
                            "Selected document: "
                            + selected_document["filename"]
                        )
                        if (
                            selected_library_document_id
                            != st.session_state.active_document_id
                        ):

                            try:

                                with st.spinner(
                                    "Restoring document and conversation..."
                                ):

                                    restored = document_service.open_document(
                                        selected_library_document_id,
                                        current_user_id,
                                    )

                                if restored is None:
                                    st.error(
                                        "Unable to open this document."
                                    )

                                else:

                                    st.session_state.active_document_id = (
                                        str(
                                            restored["document"]["document_id"]
                                        )
                                    )

                                    st.session_state.active_conversation_id = (
                                        str(
                                            restored["conversation"][
                                                "conversation_id"
                                            ]
                                        )
                                    )

                                    st.session_state.embedded_document_chunks = (
                                        restored["chunks"]
                                    )

                                    st.session_state.uploaded_document_name = (
                                        restored["document"]["filename"]
                                    )

                                    st.session_state.uploaded_document_owner_id = (
                                        current_user_id
                                    )

                                    st.session_state.uploaded_document_hash = (
                                        restored["document"]["sha256"]
                                    )

                                    st.session_state.document_messages = [
                                        {
                                            "role": message["role"],
                                            "content": message["content"],
                                            **(
                                                {"sources": message["citations"]}
                                                if message["citations"]
                                                else {}
                                            ),
                                        }
                                        for message in restored["messages"]
                                    ]

                                    st.rerun()

                            except Exception as exc:

                                log_app_exception(
                                    "persistent_document_open",
                                    exc,
                                )

                                st.error(
                                    "Unable to restore this document. "
                                    "Please try again."
                                )

                else:
                    st.info(
                        "No documents are currently ready to open."
                    )

        except Exception as exc:

            log_app_exception(
                "persistent_document_library",
                exc,
            )

            st.warning(
                "The persistent document library is not "
                "available yet."
            )


    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        key=f"document_uploader_{st.session_state.uploader_key}",
    )

    if uploaded_file is None:

        # Preserve an existing processed document when the uploader
        # is empty, including after switching application modes.

        if not st.session_state.embedded_document_chunks:
            st.info(
                "Upload a PDF to begin asking questions."
            )

    else:

        # -------------------------------------------------
        # Step 1: Validate the uploaded PDF
        # -------------------------------------------------

        is_valid, validation_message = validate_pdf_upload(
            uploaded_file
        )

        if not is_valid:

            # Invalidate the previously active document
            # when the user selects an invalid replacement.

            st.session_state.embedded_document_chunks = None
            st.session_state.uploaded_document_owner_id = None
            st.session_state.uploaded_document_hash = None
            st.session_state.uploaded_document_name = None
            st.session_state.document_messages = []
            st.session_state.document_last_activity_at = None

            st.error(validation_message)

        else:

            pdf_bytes = uploaded_file.getvalue()

            current_document_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()

            # -------------------------------------------------
            # Step 2: Process only when the document changes
            # -------------------------------------------------

            if (
                current_document_hash
                != st.session_state.uploaded_document_hash
            ):

                # Clear the previous document's session data.

                st.session_state.embedded_document_chunks = None
                st.session_state.uploaded_document_owner_id = None
                st.session_state.document_messages = []

                st.session_state.uploaded_document_hash = None
                st.session_state.uploaded_document_name = None
                st.session_state.active_document_id = None
                st.session_state.active_conversation_id = None

                try:

                    with st.spinner(
                        "Processing PDF and generating embeddings..."
                    ):

                        if persistent_documents_enabled:

                            # Persist the PDF, process it and generate
                            # embeddings through the existing service.

                            document_service = (
                                get_document_library_service()
                            )

                            upload_result = (
                                document_service.upload_document(
                                    owner_user_id=current_user_id,
                                    filename=uploaded_file.name,
                                    pdf_bytes=pdf_bytes,
                                )
                            )

                            document_id = str(
                                upload_result["document"]["document_id"]
                            )

                            # Restore the persisted chunks and conversation.

                            restored = document_service.open_document(
                                document_id,
                                current_user_id,
                            )

                            if restored is None:
                                raise RuntimeError(
                                    "Unable to restore the uploaded document."
                                )

                            embedded_chunks = restored["chunks"]

                            st.session_state.active_document_id = (
                                document_id
                            )

                            st.session_state.active_conversation_id = (
                                str(
                                    restored["conversation"][
                                        "conversation_id"
                                    ]
                                )
                            )

                            st.session_state.document_messages = [
                                {
                                    "role": message["role"],
                                    "content": message["content"],
                                    **(
                                        {"sources": message["citations"]}
                                        if message["citations"]
                                        else {}
                                    ),
                                }
                                for message in restored["messages"]
                            ]

                        else:

                            # Retain the existing in-memory processing path.

                            chunks = process_uploaded_pdf(pdf_bytes)

                            security_result = prepare_safe_evidence(chunks)
                            safe_chunks = security_result["chunks"]

                            embedded_safe_chunks = embed_document_chunks(
                                safe_chunks
                            )

                            if len(embedded_safe_chunks) != len(chunks):
                                raise ValueError(
                                    "Document embedding count does not match the original chunk count."
                                )

                            embedded_chunks = []

                            for original_chunk, safe_chunk in zip(
                                chunks,
                                embedded_safe_chunks,
                            ):

                                if (
                                    original_chunk.get("id")
                                    != safe_chunk.get("id")
                                    or original_chunk.get("page")
                                    != safe_chunk.get("page")
                                ):
                                    raise ValueError(
                                        "Document embedding order does not match the original chunks."
                                    )

                                if "embedding" not in safe_chunk:
                                    raise ValueError(
                                        "A document chunk is missing its generated embedding."
                                    )

                                embedded_chunks.append({
                                    **original_chunk,
                                    "embedding": safe_chunk["embedding"],
                                })

                    # Store the processed document in session state.

                    st.session_state.embedded_document_chunks = (
                        embedded_chunks
                    )
                    st.session_state.uploaded_document_owner_id = current_user_id

                    st.session_state.uploaded_document_hash = (
                        current_document_hash
                    )

                    st.session_state.uploaded_document_name = (
                        uploaded_file.name
                    )

                    mark_document_activity(st.session_state)

                    st.success(
                        "PDF processed successfully."
                    )

                except Exception as exc:

                    log_app_exception(
                        "pdf_processing",
                        exc,
                    )

                    # Ensure failed processing does not leave
                    # stale document data in session state.

                    st.session_state.embedded_document_chunks = None
                    st.session_state.uploaded_document_owner_id = None
                    st.session_state.uploaded_document_hash = None
                    st.session_state.uploaded_document_name = None
                    st.session_state.document_messages = []
                    st.session_state.active_document_id = None
                    st.session_state.active_conversation_id = None
                    st.session_state.document_last_activity_at = None

                    st.error(
                        "Unable to process this PDF. "
                        "Please try another document."
                    )

    # -------------------------------------------------
    # Step 3: Display document information
    # -------------------------------------------------

    if st.session_state.embedded_document_chunks:

        st.success(
            f"Active document: "
            f"{st.session_state.uploaded_document_name}"
        )

        st.caption(
            f"Indexed chunks: "
            f"{len(st.session_state.embedded_document_chunks)}"
        )

        if st.button(
            "Remove Document",
            type="secondary",
            key="remove_uploaded_document",
        ):

            st.session_state.embedded_document_chunks = None
            st.session_state.uploaded_document_owner_id = None
            st.session_state.uploaded_document_hash = None
            st.session_state.uploaded_document_name = None
            st.session_state.document_messages = []
            st.session_state.active_document_id = None
            st.session_state.active_conversation_id = None
            st.session_state.document_last_activity_at = None

            st.session_state.uploader_key += 1

            st.rerun()

        # -------------------------------------------------
        # Step 4: Display conversation history
        # -------------------------------------------------

        for msg in st.session_state.document_messages:

            with st.chat_message(msg["role"]):

                st.write(msg["content"])

                if "sources" in msg:

                    with st.expander("Sources"):

                        for chunk in msg["sources"]:

                            st.markdown(
                                f"**Page {chunk['page']}:** "
                                f"{chunk['text'][:200]}..."
                            )

        # -------------------------------------------------
        # Step 5: Ask questions about the uploaded PDF
        # -------------------------------------------------

        question = st.chat_input(
            "Ask a question about your uploaded PDF..."
        )

        if question:

            mark_document_activity(st.session_state)

            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Retrieving relevant content and generating answer..."
                ):

                    try:

                        if persistent_documents_enabled:

                            # answer_and_save() persists the user message
                            # and assistant response. Avoid duplicate writes.
                            if not st.session_state.active_conversation_id:
                                raise RuntimeError(
                                    "No active document conversation is available."
                                )

                            document_service = get_document_library_service()

                            result = document_service.answer_and_save(
                                conversation_id=(
                                    st.session_state.active_conversation_id
                                ),
                                owner_user_id=current_user_id,
                                question=question,
                                embedded_chunks=(
                                    st.session_state.embedded_document_chunks
                                ),
                            )

                            answer = result["answer"]
                            chunks = result.get("sources") or []

                        else:

                            # Preserve the existing session-based chat path.
                            st.session_state.document_messages.append(
                                {
                                    "role": "user",
                                    "content": question,
                                }
                            )

                            answer, chunks = answer_uploaded_document(
                                question=question,
                                embedded_chunks=(
                                    st.session_state.embedded_document_chunks
                                ),
                            )

                        st.write(answer)

                        if chunks:
                            with st.expander("Sources"):

                                for chunk in chunks:

                                    st.markdown(
                                        f"**Page {chunk['page']}:** "
                                        f"{chunk['text'][:200]}..."
                                    )

                        if persistent_documents_enabled:
                            st.session_state.document_messages.append(
                                {
                                    "role": "user",
                                    "content": question,
                                }
                            )

                        st.session_state.document_messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": chunks,
                            }
                        )

                    except Exception as exc:

                        log_app_exception(
                            "uploaded_document_answer",
                            exc,
                        )

                        # The persistent service saves the question before
                        # answer generation. Reload history after a failure.
                        if (
                            persistent_documents_enabled
                            and st.session_state.active_document_id
                        ):
                            try:
                                restored = get_document_library_service().open_document(
                                    st.session_state.active_document_id,
                                    current_user_id,
                                )

                                if restored is not None:
                                    st.session_state.document_messages = [
                                        {
                                            "role": message["role"],
                                            "content": message["content"],
                                            **(
                                                {"sources": message["citations"]}
                                                if message.get("citations")
                                                else {}
                                            ),
                                        }
                                        for message in restored["messages"]
                                    ]

                            except Exception as refresh_exc:
                                log_app_exception(
                                    "persistent_conversation_refresh",
                                    refresh_exc,
                                )

                        st.error(
                            "Unable to generate an answer "
                            "from this document. Please try again."
                        )



# =========================================================
# MODE 3 — FEEDBACK
# =========================================================

elif mode == "Feedback":

    from feedback_access import is_feedback_owner
    from feedback_ui import render_feedback_submission
    from feedback_dashboard_ui import render_feedback_dashboard
    from feedback_manager import FeedbackManager
    from postgres_feedback_store import PostgresFeedbackStore

    @st.cache_resource
    def get_feedback_manager():
        database_url = st.secrets.get(
            "DOCMIND_FEEDBACK_DATABASE_URL",
            os.getenv("DOCMIND_FEEDBACK_DATABASE_URL"),
        )
        store = PostgresFeedbackStore(
            database_url=database_url,
        )
        return FeedbackManager(store)

    st.subheader("DOCMIND Feedback")

    try:
        feedback_manager = get_feedback_manager()
    except Exception as exc:
        log_app_exception(
            "feedback_manager_initialization",
            exc,
        )
        st.error(
            "Feedback services are temporarily unavailable. "
            "Please try again later."
        )
    else:
        render_feedback_submission(
            feedback_manager,
            authenticated_user,
        )
        if is_feedback_owner(current_user_id):
            st.divider()

            render_feedback_dashboard(
                feedback_manager,
                authenticated_user,
            )
