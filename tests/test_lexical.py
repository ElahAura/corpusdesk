"""Tests for lexical frequency and diversity calculations."""

# AI-assisted statistical test design.

import pytest

from corpusdesk.database import init_db

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.lexical import lexical_statistics


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "lexical.db"

    init_db(db)

    corpus_id = create_corpus(
        "Test Corpus",
        db_path=db,
    )

    first_document = import_document(
        corpus_id,
        "First Text",
        "Language language matters. 2026!",
        db_path=db,
    )

    import_document(
        corpus_id,
        "Second Text",
        "Language shapes meaning.",
        db_path=db,
    )

    return db, corpus_id, first_document


def test_summary_statistics(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(corpus_id, db_path=db)

    assert result["total_tokens"] == 6
    assert result["total_types"] == 4
    assert result["hapax_count"] == 3
    assert result["type_token_ratio"] == pytest.approx(4 / 6)
    assert result["hapax_ratio"] == pytest.approx(3 / 4)


def test_raw_frequency(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(corpus_id, db_path=db)

    first = result["frequencies"][0]

    assert first["word"] == "language"
    assert first["frequency"] == 3
    assert first["rank"] == 1


def test_normalized_frequency(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(corpus_id, db_path=db)

    first = result["frequencies"][0]

    assert first["relative_frequency"] == pytest.approx(0.5)
    assert first["per_million"] == pytest.approx(500_000)


def test_document_frequency(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(corpus_id, db_path=db)

    assert result["frequencies"][0]["document_frequency"] == 2


def test_exclude_nonwords(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(corpus_id, db_path=db)

    words = {
        item["word"]
        for item in result["frequencies"]
    }

    assert words == {
        "language", "matters", "meaning", "shapes"
    }


def test_document_filter(workspace):

    db, corpus_id, document_id = workspace

    result = lexical_statistics(
        corpus_id,
        document_id=document_id,
        db_path=db,
    )

    assert result["total_tokens"] == 3
    assert result["total_types"] == 2


def test_display_limit_preserves_totals(workspace):

    db, corpus_id, _ = workspace

    result = lexical_statistics(
        corpus_id,
        limit=1,
        db_path=db,
    )

    assert len(result["frequencies"]) == 1
    assert result["total_tokens"] == 6
    assert result["total_types"] == 4


def test_empty_corpus(workspace):

    db, _, _ = workspace

    empty_id = create_corpus(
        "Empty Corpus",
        db_path=db,
    )

    result = lexical_statistics(empty_id, db_path=db)

    assert result["total_tokens"] == 0
    assert result["total_types"] == 0
    assert result["type_token_ratio"] == 0.0
    assert result["frequencies"] == []


def test_punctuation_only(workspace):

    db, _, _ = workspace

    corpus_id = create_corpus(
        "Punctuation Corpus",
        db_path=db,
    )

    import_document(
        corpus_id,
        "Symbols",
        "... 123 !!!",
        db_path=db,
    )

    result = lexical_statistics(corpus_id, db_path=db)

    assert result["total_tokens"] == 0
    assert result["hapax_ratio"] == 0.0


def test_engine_isolation(workspace):

    pytest.importorskip("spacy")

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "spaCy Text",
        "Don't stop.",
        engine="spacy",
        db_path=db,
    )

    custom = lexical_statistics(
        corpus_id,
        engine="custom",
        db_path=db,
    )

    spacy = lexical_statistics(
        corpus_id,
        engine="spacy",
        db_path=db,
    )

    assert custom["total_tokens"] == 6
    assert spacy["total_tokens"] == 3


@pytest.mark.parametrize("limit", [0, 501])
def test_invalid_limit(workspace, limit):

    db, corpus_id, _ = workspace

    with pytest.raises(ValueError):

        lexical_statistics(
            corpus_id,
            limit=limit,
            db_path=db,
        )
