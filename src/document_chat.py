
import logging

from document_retrieval import retrieve_document_chunks
from answer_generation import answer_with_chunks
from document_security import prepare_safe_evidence

logger = logging.getLogger("docmind.diagnostics")

def answer_uploaded_document(
    question,
    embedded_chunks,
    top_k=3,
):
    """Generate grounded document answers with operational stage logging.

Retrieval is restricted to the supplied document.
No Azure AI Search index is accessed.

Original chunks are retained for citation traceability.
Sanitized chunks are used for model-facing evidence.
Operational logs exclude document content and credentials.

Returns:
    (answer, retrieved_chunks)
"""

    if not question or not question.strip():
        raise ValueError("The question cannot be empty.")

    if not embedded_chunks:
        raise ValueError(
            "No uploaded document is available for answering."
        )

    # Step 1: Retrieve relevant chunks from this document only.
    try:
        retrieved_chunks = retrieve_document_chunks(
            question=question,
            embedded_chunks=embedded_chunks,
            top_k=top_k,
        )
        logger.warning(
            "DOCMIND_UPLOAD_DIAG stage=retrieval status=success "
            "retrieved_chunks=%s",
            len(retrieved_chunks),
        )
    except Exception as exc:
        logger.error(
            "DOCMIND_UPLOAD_DIAG stage=retrieval status=failed "
            "exception_type=%s",
            type(exc).__name__,
        )
        raise

    if not retrieved_chunks:
        return (
            "I don't have enough information in the provided document.",
            [],
        )

    # Step 2: Prepare sanitized evidence.
    try:
        security_result = prepare_safe_evidence(retrieved_chunks)
        safe_chunks = security_result["chunks"]
        logger.warning(
            "DOCMIND_UPLOAD_DIAG stage=evidence_sanitization "
            "status=success safe_chunks=%s",
            len(safe_chunks),
        )
    except Exception as exc:
        logger.error(
            "DOCMIND_UPLOAD_DIAG stage=evidence_sanitization "
            "status=failed exception_type=%s",
            type(exc).__name__,
        )
        raise

    # Step 3: Generate and validate the answer.
    try:
        answer, sources = answer_with_chunks(
            question,
            retrieved_chunks,
            model_chunks=safe_chunks,
            safe_evidence=safe_chunks,
        )
        logger.warning(
            "DOCMIND_UPLOAD_DIAG stage=answer_generation "
            "status=success source_count=%s",
            len(sources),
        )
    except Exception as exc:
        logger.error(
            "DOCMIND_UPLOAD_DIAG stage=answer_generation "
            "status=failed exception_type=%s",
            type(exc).__name__,
        )
        raise

    return answer, sources