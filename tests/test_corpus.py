"""Tests for corpus management and document import."""

# AI-assisted test design, including transaction rollback.

import sqlite3

from contextlib import closing

import pytest

from corpusdesk.database import (
    init_db,
    get_connection,
)

from corpusdesk.corpus import (
    create_corpus,
    list_corpora,
    update_corpus,
    delete_corpus,
    import_document,
    list_documents,
    get_document,
    delete_document,
)


@pytest.fixture
def db_path(tmp_path):

    path = tmp_path / "corpusdesk.db"

    init_db(path)

    return path


@pytest.fixture
def corpus_id(db_path):

    return create_corpus(
        "Test Corpus",
        db_path=db_path,
    )


def test_create_corpus(db_path):

    identifier = create_corpus(
        "Linguistics",
        "Research texts",
        db_path=db_path,
    )

    corpora = list_corpora(db_path)

    assert len(corpora) == 1
    assert corpora[0]["corpus_id"] == identifier
    assert corpora[0]["name"] == "Linguistics"
    assert corpora[0]["document_count"] == 0


@pytest.mark.parametrize("name", ["", "   ", None])
def test_invalid_corpus_name(db_path, name):

    with pytest.raises(ValueError):
        create_corpus(name, db_path=db_path)


def test_update_corpus(db_path, corpus_id):

    assert update_corpus(
        corpus_id,
        "Updated Corpus",
        db_path=db_path,
    )

    assert list_corpora(db_path)[0]["name"] == "Updated Corpus"


def test_document_import(db_path, corpus_id):

    identifier = import_document(
        corpus_id,
        "Introduction",
        "Language matters.",
        db_path=db_path,
    )

    document = get_document(identifier, db_path)

    assert document["title"] == "Introduction"
    assert document["content"] == "Language matters."
    assert document["engine"] == "custom"
    assert document["engine_version"] == "1.0.0"


def test_original_content_preservation(db_path, corpus_id):

    text = "  Language\nmatters.  "

    identifier = import_document(
        corpus_id,
        "Original text",
        text,
        db_path=db_path,
    )

    assert get_document(
        identifier,
        db_path,
    )["content"] == text


def test_vocabulary_deduplication(db_path, corpus_id):

    import_document(
        corpus_id,
        "Repeated words",
        "Language language LANGUAGE.",
        db_path=db_path,
    )

    with closing(get_connection(db_path)) as connection:

        vocabulary_count = connection.execute(
            "SELECT COUNT(*) FROM vocabulary"
        ).fetchone()[0]

        token_count = connection.execute(
            "SELECT COUNT(*) FROM tokens"
        ).fetchone()[0]

    assert vocabulary_count == 2
    assert token_count == 4


def test_vocabulary_shared_across_documents(
    db_path,
    corpus_id,
):

    for title in ("First", "Second"):

        import_document(
            corpus_id,
            title,
            "Language.",
            db_path=db_path,
        )

    with closing(get_connection(db_path)) as connection:

        count = connection.execute(
            "SELECT COUNT(*) FROM vocabulary"
        ).fetchone()[0]

    assert count == 2


def test_document_listing(db_path, corpus_id):

    import_document(
        corpus_id,
        "First document",
        "Language matters.",
        db_path=db_path,
    )

    documents = list_documents(corpus_id, db_path)

    assert len(documents) == 1
    assert documents[0]["token_count"] == 3

    assert list_corpora(db_path)[0]["document_count"] == 1


@pytest.mark.parametrize("content", ["", "  ", "\x00"])
def test_invalid_document_content(
    db_path,
    corpus_id,
    content,
):

    with pytest.raises(ValueError):

        import_document(
            corpus_id,
            "Invalid document",
            content,
            db_path=db_path,
        )

    assert list_documents(corpus_id, db_path) == []


def test_nonexistent_corpus(db_path):

    with pytest.raises(ValueError, match="does not exist"):

        import_document(
            999,
            "Document",
            "Language matters.",
            db_path=db_path,
        )


def test_document_deletion(db_path, corpus_id):

    identifier = import_document(
        corpus_id,
        "Temporary document",
        "Language matters.",
        db_path=db_path,
    )

    assert delete_document(identifier, db_path)

    assert get_document(identifier, db_path) is None

    with closing(get_connection(db_path)) as connection:

        assert connection.execute(
            "SELECT COUNT(*) FROM tokens"
        ).fetchone()[0] == 0

        assert connection.execute(
            "SELECT COUNT(*) FROM document_processing"
        ).fetchone()[0] == 0


def test_corpus_cascade_deletion(db_path, corpus_id):

    import_document(
        corpus_id,
        "Document",
        "Language matters.",
        db_path=db_path,
    )

    assert delete_corpus(corpus_id, db_path)

    assert list_corpora(db_path) == []

    with closing(get_connection(db_path)) as connection:

        for table in (
            "documents",
            "tokens",
            "document_processing",
        ):
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            assert count == 0


def test_spacy_document_import(db_path, corpus_id):

    pytest.importorskip("spacy")

    identifier = import_document(
        corpus_id,
        "Contractions",
        "Don't stop.",
        engine="spacy",
        db_path=db_path,
    )

    document = get_document(identifier, db_path)

    assert document["engine"] == "spacy"

    assert list_documents(
        corpus_id,
        db_path,
    )[0]["token_count"] == 4


def test_transaction_rollback(db_path, corpus_id):

    with closing(get_connection(db_path)) as connection:

        connection.executescript(
            """
            CREATE TRIGGER reject_second_token
            BEFORE INSERT ON tokens
            WHEN NEW.position = 2
            BEGIN
                SELECT RAISE(ABORT, 'Simulated import failure');
            END;
            """
        )

    with pytest.raises(sqlite3.IntegrityError):

        import_document(
            corpus_id,
            "Failed document",
            "Language matters.",
            db_path=db_path,
        )

    with closing(get_connection(db_path)) as connection:

        for table in (
            "documents",
            "tokens",
            "vocabulary",
            "document_processing",
        ):
            count = connection.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            assert count == 0