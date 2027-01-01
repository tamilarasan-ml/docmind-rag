-- DOCMIND document gateway: durable identity assertion replay protection.
-- Local migration only. Do not execute against Neon yet.

CREATE SCHEMA IF NOT EXISTS docmind_documents;

CREATE TABLE IF NOT EXISTS docmind_documents.identity_assertion_replays (
    jti UUID PRIMARY KEY,
    user_id TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_identity_assertion_replays_expires_at
    ON docmind_documents.identity_assertion_replays (expires_at);
