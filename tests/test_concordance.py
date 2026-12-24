"""Tests for exact word, phrase and context retrieval."""

# AI-assisted test design for phrase and document boundaries.

import pytest

from corpusdesk.database import init_db

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.concordance import search_concordance


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "concordance.db"

    init_db(db)

    corpus_id = create_corpus(
        "Language Corpus",
        db_path=db,
    )

    document_id = import_document(
        corpus_id,
        "Research Text",
        "Human language matters. Language shapes cognition.",
        db_path=db,
    )

    return db, corpus_id, document_id


def test_word_search(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "language",
        db_path=db,
    )

    assert len(results) == 2

    assert results[0]["keyword"] == "language"
    assert results[1]["keyword"] == "Language"


def test_case_insensitive_search(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "LANGUAGE",
        db_path=db,
    )

    assert len(results) == 2


def test_exact_token_search(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "lang",
        db_path=db,
    )

    assert results == []


def test_phrase_search(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "human language",
        db_path=db,
    )

    assert len(results) == 1
    assert results[0]["keyword"] == "Human language"


def test_nonconsecutive_phrase(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "human matters",
        db_path=db,
    )

    assert results == []


def test_context_window(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "language",
        window=1,
        db_path=db,
    )

    assert results[0]["left_context"].strip() == "Human"
    assert results[0]["right_context"].strip() == "matters"


def test_zero_context(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "language",
        window=0,
        db_path=db,
    )

    assert results[0]["left_context"] == ""
    assert results[0]["right_context"] == ""


def test_document_filter(workspace):

    db, corpus_id, first_document = workspace

    import_document(
        corpus_id,
        "Second Text",
        "Language is important.",
        db_path=db,
    )

    results = search_concordance(
        corpus_id,
        "language",
        document_id=first_document,
        db_path=db,
    )

    assert len(results) == 2

    assert all(
        result["document_id"] == first_document
        for result in results
    )


def test_corpus_isolation(workspace):

    db, corpus_id, _ = workspace

    other_corpus = create_corpus(
        "Other Corpus",
        db_path=db,
    )

    import_document(
        other_corpus,
        "Unrelated Text",
        "Language.",
        db_path=db,
    )

    results = search_concordance(
        corpus_id,
        "language",
        db_path=db,
    )

    assert len(results) == 2


def test_no_cross_document_phrase(workspace):

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "First Fragment",
        "Computational",
        db_path=db,
    )

    import_document(
        corpus_id,
        "Second Fragment",
        "linguistics",
        db_path=db,
    )

    results = search_concordance(
        corpus_id,
        "computational linguistics",
        db_path=db,
    )

    assert results == []


def test_unicode_search(workspace):

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "Unicode Text",
        "Café and CAFE\u0301.",
        db_path=db,
    )

    results = search_concordance(
        corpus_id,
        "café",
        db_path=db,
    )

    assert len(results) == 2

    assert results[0]["keyword"] == "Café"
    assert results[1]["keyword"] == "CAFE\u0301"


def test_result_limit(workspace):

    db, corpus_id, _ = workspace

    results = search_concordance(
        corpus_id,
        "language",
        limit=1,
        db_path=db,
    )

    assert len(results) == 1


@pytest.mark.parametrize("query", ["", "   "])
def test_invalid_query(workspace, query):

    db, corpus_id, _ = workspace

    with pytest.raises(ValueError):
        search_concordance(
            corpus_id,
            query,
            db_path=db,
        )


@pytest.mark.parametrize("window", [-1, 31])
def test_invalid_window(workspace, window):

    db, corpus_id, _ = workspace

    with pytest.raises(ValueError):
        search_concordance(
            corpus_id,
            "language",
            window=window,
            db_path=db,
        )


def test_engine_isolation(workspace):

    pytest.importorskip("spacy")

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "Custom Text",
        "Don't stop.",
        engine="custom",
        db_path=db,
    )

    import_document(
        corpus_id,
        "spaCy Text",
        "Don't stop.",
        engine="spacy",
        db_path=db,
    )

    for engine in ("custom", "spacy"):

        results = search_concordance(
            corpus_id,
            "don't",
            engine=engine,
            db_path=db,
        )

        assert len(results) == 1
        assert results[0]["keyword"] == "Don't"