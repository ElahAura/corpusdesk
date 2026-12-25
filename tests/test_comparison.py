"""Tests for comparative corpus analysis."""

# AI-assisted comparative statistics test design.

import pytest

from corpusdesk.database import init_db

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.comparison import compare_corpora


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "comparison.db"

    init_db(db)

    a = create_corpus("Corpus A", db_path=db)
    b = create_corpus("Corpus B", db_path=db)

    import_document(
        a,
        "Text A",
        "language language cognition.",
        db_path=db,
    )

    import_document(
        b,
        "Text B",
        "language learning learning learning.",
        db_path=db,
    )

    return db, a, b


def test_corpus_totals(workspace):

    db, a, b = workspace

    result = compare_corpora(a, b, db_path=db)

    assert result["total_a"] == 3
    assert result["total_b"] == 4
    assert result["types_a"] == 2
    assert result["types_b"] == 2


def test_vocabulary_overlap(workspace):

    db, a, b = workspace

    result = compare_corpora(a, b, db_path=db)

    assert result["shared_types"] == 1
    assert result["union_types"] == 3
    assert result["exclusive_a"] == 1
    assert result["exclusive_b"] == 1
    assert result["jaccard"] == pytest.approx(1 / 3)


def test_normalized_frequencies(workspace):

    db, a, b = workspace

    result = compare_corpora(a, b, db_path=db)

    word = next(
        item for item in result["words"]
        if item["word"] == "language"
    )

    assert word["count_a"] == 2
    assert word["count_b"] == 1

    assert word["rate_a"] == pytest.approx(
        2 / 3 * 1_000_000
    )

    assert word["rate_b"] == pytest.approx(250_000)

    assert word["difference"] == pytest.approx(
        (2 / 3 - 1 / 4) * 1_000_000
    )


def test_absent_word(workspace):

    db, a, b = workspace

    result = compare_corpora(a, b, db_path=db)

    word = next(
        item for item in result["words"]
        if item["word"] == "learning"
    )

    assert word["count_a"] == 0
    assert word["rate_a"] == 0
    assert word["difference"] == -750_000


def test_difference_ranking(workspace):

    db, a, b = workspace

    result = compare_corpora(a, b, db_path=db)

    assert result["words"][0]["word"] == "learning"


def test_limit_preserves_totals(workspace):

    db, a, b = workspace

    result = compare_corpora(
        a, b, limit=1, db_path=db
    )

    assert len(result["words"]) == 1
    assert result["union_types"] == 3
    assert result["jaccard"] == pytest.approx(1 / 3)


def test_same_corpus_rejected(workspace):

    db, a, _ = workspace

    with pytest.raises(ValueError):
        compare_corpora(a, a, db_path=db)


def test_empty_corpus(workspace):

    db, a, _ = workspace

    empty = create_corpus("Empty", db_path=db)

    result = compare_corpora(a, empty, db_path=db)

    assert result["total_b"] == 0
    assert result["jaccard"] == 0
    assert result["comparable"] is False

    assert all(
        item["difference"] is None
        and item["rate_b"] is None
        for item in result["words"]
    )


def test_both_empty(workspace):

    db, _, _ = workspace

    a = create_corpus("Empty A", db_path=db)
    b = create_corpus("Empty B", db_path=db)

    result = compare_corpora(a, b, db_path=db)

    assert result["jaccard"] is None
    assert result["words"] == []


def test_engine_isolation(workspace):

    pytest.importorskip("spacy")

    db, a, b = workspace

    import_document(
        a,
        "spaCy Text",
        "Human language.",
        engine="spacy",
        db_path=db,
    )

    result = compare_corpora(a, b, db_path=db)

    assert result["total_a"] == 3

    result = compare_corpora(
        a, b, engine="spacy", db_path=db
    )

    assert result["total_a"] == 2
    assert result["total_b"] == 0


def test_missing_corpus(workspace):

    db, a, _ = workspace

    with pytest.raises(ValueError):
        compare_corpora(a, 999, db_path=db)


def test_invalid_limit(workspace):

    db, a, b = workspace

    with pytest.raises(ValueError):
        compare_corpora(a, b, limit=0, db_path=db)
