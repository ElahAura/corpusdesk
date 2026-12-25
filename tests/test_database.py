"""Tests for CorpusDesk database architecture and integrity."""

# AI assistance: ChatGPT assisted with test design,
# pytest fixtures and database constraint test examples.

import sqlite3
from contextlib import closing

import pytest

from corpusdesk.database import get_connection, init_db


@pytest.fixture
def db(tmp_path):
    """Create an isolated temporary database for each test."""

    db_path = tmp_path / "test_corpusdesk.db"

    init_db(db_path)

    with closing(get_connection(db_path)) as connection:
        yield connection
def create_sample_data(db):
    """Insert a small, valid linguistic dataset."""

    corpus_id = db.execute(
        "INSERT INTO corpora (name) VALUES (?)",
        ("Test Corpus",),
    ).lastrowid

    document_id = db.execute(
        """
        INSERT INTO documents (corpus_id, title, content)
        VALUES (?, ?, ?)
        """,
        (corpus_id, "Test Document", "Language matters."),
    ).lastrowid

    word_id = db.execute(
        "INSERT INTO vocabulary (normalized_form) VALUES (?)",
        ("language",),
    ).lastrowid

    token_id = db.execute(
        """
        INSERT INTO tokens (
            document_id, word_id, position,
            original_form, token_kind,
            char_start, char_end
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            word_id,
            1,
            "Language",
            "word",
            0,
            8,
        ),
    ).lastrowid

    db.commit()

    return corpus_id, document_id, word_id, token_id

def test_database_tables(db):
    tables = db.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        AND name NOT LIKE 'sqlite_%'
    """).fetchall()

    actual = {row["name"] for row in tables}

    expected = {
        "corpora",
        "documents",
        "vocabulary",
        "tokens",
        "annotations",
        "document_processing",
        "document_annotation_runs",
    }

    assert actual == expected


def test_database_indexes(db):
    indexes = db.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'index'
        AND name NOT LIKE 'sqlite_%'
    """).fetchall()

    actual = {row["name"] for row in indexes}

    expected = {
        "idx_documents_corpus_id",
        "idx_tokens_word_id",
        "idx_annotations_category_label",
    }

    assert actual == expected


def test_foreign_keys_enabled(db):
    result = db.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0]

    assert result == 1


def test_database_integrity(db):
    result = db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    assert result == "ok"


def test_repeated_initialisation(tmp_path):
    db_path = tmp_path / "repeat.db"

    init_db(db_path)

    with closing(get_connection(db_path)) as connection:
        connection.execute(
            "INSERT INTO corpora (name) VALUES (?)",
            ("Existing Corpus",),
        )
        connection.commit()

    init_db(db_path)

    with closing(get_connection(db_path)) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM corpora"
        ).fetchone()[0]

        assert count == 1

def test_valid_corpus(db):
    db.execute(
        "INSERT INTO corpora (name) VALUES (?)",
        ("Academic English",),
    )

    row = db.execute(
        "SELECT name, created_at FROM corpora"
    ).fetchone()

    assert row["name"] == "Academic English"
    assert row["created_at"] is not None


@pytest.mark.parametrize("name", [None, "", "   "])
def test_invalid_corpus_name(db, name):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO corpora (name) VALUES (?)",
            (name,),
        )


def test_invalid_document_corpus(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO documents (corpus_id, title, content)
            VALUES (?, ?, ?)
            """,
            (9999, "Document", "Some text."),
        )


def test_duplicate_document_titles(db):
    corpus_id, _, _, _ = create_sample_data(db)

    db.execute(
        """
        INSERT INTO documents (corpus_id, title, content)
        VALUES (?, ?, ?)
        """,
        (corpus_id, "Test Document", "Different content."),
    )

    count = db.execute(
        "SELECT COUNT(*) FROM documents"
    ).fetchone()[0]

    assert count == 2

def test_duplicate_vocabulary(db):
    create_sample_data(db)

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO vocabulary (normalized_form)
            VALUES (?)
            """,
            ("language",),
        )


def test_duplicate_token_position(db):
    _, document_id, word_id, _ = create_sample_data(db)

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO tokens (
                document_id, word_id, position,
                original_form, token_kind,
                char_start, char_end
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id, word_id, 1,
                "Language", "word", 0, 8,
            ),
        )


def test_invalid_token_kind(db):
    _, document_id, word_id, _ = create_sample_data(db)

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO tokens (
                document_id, word_id, position,
                original_form, token_kind,
                char_start, char_end
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id, word_id, 2,
                "matters", "invalid_kind", 9, 16,
            ),
        )


@pytest.mark.parametrize(
    "char_start, char_end",
    [
        (-1, 8),
        (8, 8),
        (9, 3),
    ],
)
def test_invalid_character_offsets(db, char_start, char_end):
    _, document_id, word_id, _ = create_sample_data(db)

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO tokens (
                document_id, word_id, position,
                original_form, token_kind,
                char_start, char_end
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id, word_id, 2,
                "Language", "word",
                char_start, char_end,
            ),
        )


def test_token_alignment(db):
    _, _, _, token_id = create_sample_data(db)

    row = db.execute(
        """
        SELECT
            documents.content,
            tokens.original_form,
            tokens.char_start,
            tokens.char_end
        FROM tokens
        JOIN documents
            ON tokens.document_id = documents.document_id
        WHERE tokens.token_id = ?
        """,
        (token_id,),
    ).fetchone()

    extracted = row["content"][
        row["char_start"]:row["char_end"]
    ]

    assert extracted == row["original_form"]

def test_multiple_annotation_categories(db):
    _, _, _, token_id = create_sample_data(db)

    db.executemany(
        """
        INSERT INTO annotations (token_id, category, label)
        VALUES (?, ?, ?)
        """,
        [
            (token_id, "POS", "NOUN"),
            (token_id, "NUMBER", "SINGULAR"),
        ],
    )

    count = db.execute(
        """
        SELECT COUNT(*)
        FROM annotations
        WHERE token_id = ?
        """,
        (token_id,),
    ).fetchone()[0]

    assert count == 2


def test_duplicate_annotation_category(db):
    _, _, _, token_id = create_sample_data(db)

    db.execute(
        """
        INSERT INTO annotations (token_id, category, label)
        VALUES (?, ?, ?)
        """,
        (token_id, "POS", "NOUN"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO annotations (token_id, category, label)
            VALUES (?, ?, ?)
            """,
            (token_id, "POS", "VERB"),
        )
def test_multiple_annotation_categories(db):
    _, _, _, token_id = create_sample_data(db)

    db.executemany(
        """
        INSERT INTO annotations (token_id, category, label)
        VALUES (?, ?, ?)
        """,
        [
            (token_id, "POS", "NOUN"),
            (token_id, "NUMBER", "SINGULAR"),
        ],
    )

    count = db.execute(
        """
        SELECT COUNT(*)
        FROM annotations
        WHERE token_id = ?
        """,
        (token_id,),
    ).fetchone()[0]

    assert count == 2


def test_duplicate_annotation_category(db):
    _, _, _, token_id = create_sample_data(db)

    db.execute(
        """
        INSERT INTO annotations (token_id, category, label)
        VALUES (?, ?, ?)
        """,
        (token_id, "POS", "NOUN"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO annotations (token_id, category, label)
            VALUES (?, ?, ?)
            """,
            (token_id, "POS", "VERB"),
        )
def test_cascade_deletion(db):
    corpus_id, _, word_id, token_id = create_sample_data(db)

    db.execute(
        """
        INSERT INTO annotations (token_id, category, label)
        VALUES (?, ?, ?)
        """,
        (token_id, "POS", "NOUN"),
    )

    db.execute(
        "DELETE FROM corpora WHERE corpus_id = ?",
        (corpus_id,),
    )

    for table in ("corpora", "documents", "tokens", "annotations"):
        count = db.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        assert count == 0

    vocabulary = db.execute(
        "SELECT * FROM vocabulary WHERE word_id = ?",
        (word_id,),
    ).fetchone()

    assert vocabulary is not None

    assert db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == []


def test_referenced_vocabulary_deletion(db):
    _, _, word_id, _ = create_sample_data(db)

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "DELETE FROM vocabulary WHERE word_id = ?",
            (word_id,),
        )


def test_unused_vocabulary_deletion(db):
    db.execute(
        """
        INSERT INTO vocabulary (normalized_form)
        VALUES (?)
        """,
        ("unused",),
    )

    db.execute(
        "DELETE FROM vocabulary WHERE normalized_form = ?",
        ("unused",),
    )

    count = db.execute(
        "SELECT COUNT(*) FROM vocabulary"
    ).fetchone()[0]

    assert count == 0
