
-- DOCMIND Persistent Document Management
-- Migration: 001
-- Purpose: Create isolated document persistence schema.
-- Execution: Explicit migration only. Never run automatically at app startup.

CREATE SCHEMA IF NOT EXISTS docmind_documents;

-- ---------------------------------------------------------
-- 1. Documents
-- ---------------------------------------------------------

CREATE TABLE docmind_documents.documents (
    document_id UUID PRIMARY KEY,
    owner_user_id VARCHAR(64) NOT NULL,

    filename TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL,
    blob_name TEXT NOT NULL UNIQUE,

    mime_type TEXT NOT NULL DEFAULT 'application/pdf',
    size_bytes BIGINT NOT NULL CHECK (size_bytes > 0),

    page_count INTEGER CHECK (page_count > 0),
    chunk_count INTEGER CHECK (chunk_count >= 0),

    embedding_model TEXT,
    embedding_dimensions INTEGER,
    embedding_encoding TEXT NOT NULL DEFAULT 'float32-le',

    status TEXT NOT NULL DEFAULT 'uploading'
        CHECK (status IN (
            'uploading',
            'processing',
            'ready',
            'failed',
            'deleting',
            'deleted'
        )),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    deleted_at TIMESTAMPTZ,

    CONSTRAINT uq_documents_id_owner
        UNIQUE (document_id, owner_user_id),

    CONSTRAINT chk_documents_sha256
        CHECK (sha256 ~ '^[0-9a-f]{64}$'),

    CONSTRAINT chk_documents_embedding_dimensions
        CHECK (
            embedding_dimensions IS NULL
            OR embedding_dimensions > 0
        )
);

CREATE INDEX idx_documents_owner_status
    ON docmind_documents.documents
    (owner_user_id, status, created_at DESC);

CREATE INDEX idx_documents_owner_hash
    ON docmind_documents.documents
    (owner_user_id, sha256);


-- ---------------------------------------------------------
-- 2. Document chunks and embeddings
-- ---------------------------------------------------------

CREATE TABLE docmind_documents.document_chunks (
    chunk_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    document_id UUID NOT NULL,
    owner_user_id VARCHAR(64) NOT NULL,

    chunk_key TEXT NOT NULL,
    chunk_text TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number > 0),
    chunk_order INTEGER NOT NULL CHECK (chunk_order >= 0),

    embedding BYTEA NOT NULL,
    embedding_dimensions INTEGER NOT NULL
        CHECK (embedding_dimensions > 0),
    embedding_encoding TEXT NOT NULL DEFAULT 'float32-le',

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_document_chunk_key
        UNIQUE (document_id, chunk_key),

    CONSTRAINT fk_chunks_document_owner
        FOREIGN KEY (document_id, owner_user_id)
        REFERENCES docmind_documents.documents
            (document_id, owner_user_id)
        ON DELETE RESTRICT,

    CONSTRAINT chk_chunk_embedding_size
        CHECK (
            octet_length(embedding) = embedding_dimensions * 4
        )
);

CREATE INDEX idx_chunks_document_order
    ON docmind_documents.document_chunks
    (document_id, owner_user_id, chunk_order);


-- ---------------------------------------------------------
-- 3. One conversation per document
-- ---------------------------------------------------------

CREATE TABLE docmind_documents.conversations (
    conversation_id UUID PRIMARY KEY,

    document_id UUID NOT NULL UNIQUE,
    owner_user_id VARCHAR(64) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT uq_conversation_id_owner
        UNIQUE (conversation_id, owner_user_id),

    CONSTRAINT fk_conversations_document_owner
        FOREIGN KEY (document_id, owner_user_id)
        REFERENCES docmind_documents.documents
            (document_id, owner_user_id)
        ON DELETE RESTRICT
);

CREATE INDEX idx_conversations_owner
    ON docmind_documents.conversations
    (owner_user_id, updated_at DESC);


-- ---------------------------------------------------------
-- 4. Conversation messages
-- ---------------------------------------------------------

CREATE TABLE docmind_documents.conversation_messages (
    message_id UUID PRIMARY KEY,

    conversation_id UUID NOT NULL,
    owner_user_id VARCHAR(64) NOT NULL,

    role TEXT NOT NULL
        CHECK (role IN ('user', 'assistant')),

    content TEXT NOT NULL,
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT fk_messages_conversation_owner
        FOREIGN KEY (conversation_id, owner_user_id)
        REFERENCES docmind_documents.conversations
            (conversation_id, owner_user_id)
        ON DELETE RESTRICT,

    CONSTRAINT chk_message_citations_array
        CHECK (jsonb_typeof(citations) = 'array')
);

CREATE INDEX idx_messages_conversation_time
    ON docmind_documents.conversation_messages
    (conversation_id, owner_user_id, created_at);


-- Migration complete.
-- No application tables outside docmind_documents are modified.
