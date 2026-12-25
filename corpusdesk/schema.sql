-- CorpusDesk database schema
-- AI assistance: ChatGPT assisted with schema design,
-- SQL examples and explanations of database constraints.

-- 1. Corpora
CREATE TABLE IF NOT EXISTS corpora (
    corpus_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    description TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Documents
CREATE TABLE IF NOT EXISTS documents (
    document_id INTEGER PRIMARY KEY,
    corpus_id INTEGER NOT NULL,
    title TEXT NOT NULL CHECK (length(trim(title)) > 0),
    author TEXT,
    genre TEXT,
    source TEXT,
    content TEXT NOT NULL CHECK (length(trim(content)) > 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (corpus_id)
        REFERENCES corpora(corpus_id)
        ON DELETE CASCADE
);

-- 3. Vocabulary
CREATE TABLE IF NOT EXISTS vocabulary (
    word_id INTEGER PRIMARY KEY,
    normalized_form TEXT NOT NULL UNIQUE
        CHECK (length(trim(normalized_form)) > 0)
);

-- 4. Tokens
CREATE TABLE IF NOT EXISTS tokens (
    token_id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL,
    word_id INTEGER NOT NULL,

    position INTEGER NOT NULL
        CHECK (position >= 1),

    original_form TEXT NOT NULL
        CHECK (length(original_form) > 0),

    token_kind TEXT NOT NULL
        CHECK (token_kind IN ('word', 'number', 'punctuation')),

    char_start INTEGER NOT NULL
        CHECK (char_start >= 0),

    char_end INTEGER NOT NULL
        CHECK (char_end > char_start),

    FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE,

    FOREIGN KEY (word_id)
        REFERENCES vocabulary(word_id)
        ON DELETE RESTRICT,

    UNIQUE (document_id, position)
);

-- 5. Annotations
CREATE TABLE IF NOT EXISTS annotations (
    annotation_id INTEGER PRIMARY KEY,
    token_id INTEGER NOT NULL,

    category TEXT NOT NULL
        CHECK (length(trim(category)) > 0),

    label TEXT NOT NULL
        CHECK (length(trim(label)) > 0),

    note TEXT,

    created_at TEXT NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (token_id)
        REFERENCES tokens(token_id)
        ON DELETE CASCADE,

    UNIQUE (token_id, category)
);

-- 6. Database indexes

-- Retrieve documents belonging to a corpus
CREATE INDEX IF NOT EXISTS idx_documents_corpus_id
    ON documents(corpus_id);

-- Retrieve occurrences of vocabulary entries
CREATE INDEX IF NOT EXISTS idx_tokens_word_id
    ON tokens(word_id);

-- Retrieve tokens by linguistic category and label
CREATE INDEX IF NOT EXISTS idx_annotations_category_label
    ON annotations(category, label);

-- Document processing provenance

CREATE TABLE IF NOT EXISTS document_processing (
    document_id INTEGER PRIMARY KEY,

    engine TEXT NOT NULL
        CHECK (engine IN ('custom', 'spacy')),

    engine_version TEXT NOT NULL,

    policy_version TEXT NOT NULL,

    unicode_version TEXT NOT NULL,

    processed_at TEXT NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE
);

-- Automatic linguistic annotation provenance

CREATE TABLE IF NOT EXISTS document_annotation_runs (
    document_id INTEGER PRIMARY KEY,

    model_name TEXT NOT NULL,

    model_version TEXT NOT NULL,

    spacy_version TEXT NOT NULL,

    annotated_at TEXT NOT NULL
        DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (document_id)
        REFERENCES documents(document_id)
        ON DELETE CASCADE
);
