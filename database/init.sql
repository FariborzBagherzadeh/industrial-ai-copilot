CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    collection_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,

    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,

    text TEXT NOT NULL,

    word_start INTEGER NOT NULL,
    word_end INTEGER NOT NULL,
    strategy TEXT NOT NULL,

    embedding_model TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (collection_id, chunk_id)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document
ON document_chunks (collection_id, document_name);