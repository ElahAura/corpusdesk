"""Tests for pair extraction and lexical association scores."""

# AI-assisted statistical test design and boundary checks.

from math import log2

import pytest

from corpusdesk.database import init_db

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.collocations import collocation_statistics


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "collocations.db"

    init_db(db)

    corpus_id = create_corpus(
        "Collocation Corpus",
        db_path=db,
    )

    document_id = import_document(
        corpus_id,
        "Controlled Text",
        "a b a b. a c",
        db_path=db,
    )

    return db, corpus_id, document_id


def test_pair_counts(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        db_path=db,
    )

    assert result["total_pairs"] == 4
    assert result["unique_pairs"] == 3

    pairs = {
        (r["left_word"], r["right_word"]): r["frequency"]
        for r in result["collocations"]
    }

    assert pairs == {
        ("a", "b"): 2,
        ("b", "a"): 1,
        ("a", "c"): 1,
    }


def test_pmi_and_marginals(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        db_path=db,
    )

    pair = next(
        r for r in result["collocations"]
        if r["left_word"] == "a"
        and r["right_word"] == "b"
    )

    assert pair["left_count"] == 3
    assert pair["right_count"] == 2

    assert pair["expected_count"] == pytest.approx(1.5)
    assert pair["pmi"] == pytest.approx(log2(4 / 3))
    assert pair["per_million"] == pytest.approx(500_000)


def test_minimum_frequency(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=2,
        db_path=db,
    )

    assert len(result["collocations"]) == 1

    pair = result["collocations"][0]

    assert pair["frequency"] == 2
    assert pair["pmi"] == pytest.approx(log2(4 / 3))
    assert result["total_pairs"] == 4


def test_focus_word(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        focus="B",
        min_count=1,
        db_path=db,
    )

    assert len(result["collocations"]) == 2

    assert all(
        "b" in (r["left_word"], r["right_word"])
        for r in result["collocations"]
    )


def test_frequency_ranking(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        ranking="frequency",
        db_path=db,
    )

    assert result["collocations"][0]["frequency"] == 2


def test_pmi_ranking(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        ranking="pmi",
        db_path=db,
    )

    first = result["collocations"][0]

    assert first["left_word"] == "b"
    assert first["right_word"] == "a"
    assert first["pmi"] == pytest.approx(2.0)


def test_no_cross_document_pairs(workspace):

    db, _, _ = workspace

    corpus_id = create_corpus(
        "Boundary Corpus",
        db_path=db,
    )

    for word in ("language", "processing"):

        import_document(
            corpus_id,
            word,
            word,
            db_path=db,
        )

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        db_path=db,
    )

    assert result["total_pairs"] == 0


def test_punctuation_and_numbers_interrupt_pairs(workspace):

    db, _, _ = workspace

    corpus_id = create_corpus(
        "Boundary Corpus",
        db_path=db,
    )

    import_document(
        corpus_id,
        "Boundary Text",
        "language, processing 2026 cognition",
        db_path=db,
    )

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        db_path=db,
    )

    assert result["total_pairs"] == 0


def test_document_filter(workspace):

    db, corpus_id, document_id = workspace

    import_document(
        corpus_id,
        "Second Text",
        "human language processing",
        db_path=db,
    )

    result = collocation_statistics(
        corpus_id,
        document_id=document_id,
        min_count=1,
        db_path=db,
    )

    assert result["total_pairs"] == 4


def test_engine_isolation(workspace):

    pytest.importorskip("spacy")

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "spaCy Text",
        "Human language processing.",
        engine="spacy",
        db_path=db,
    )

    custom = collocation_statistics(
        corpus_id,
        engine="custom",
        db_path=db,
    )

    spacy = collocation_statistics(
        corpus_id,
        engine="spacy",
        min_count=1,
        db_path=db,
    )

    assert custom["total_pairs"] == 4
    assert spacy["total_pairs"] == 2


def test_empty_corpus(workspace):

    db, _, _ = workspace

    corpus_id = create_corpus(
        "Empty Corpus",
        db_path=db,
    )

    result = collocation_statistics(
        corpus_id,
        db_path=db,
    )

    assert result["total_pairs"] == 0
    assert result["unique_pairs"] == 0
    assert result["collocations"] == []


def test_result_limit(workspace):

    db, corpus_id, _ = workspace

    result = collocation_statistics(
        corpus_id,
        min_count=1,
        limit=1,
        db_path=db,
    )

    assert len(result["collocations"]) == 1
    assert result["eligible_pairs"] == 3
    assert result["total_pairs"] == 4


@pytest.mark.parametrize(
    "options",
    [
        {"min_count": 0},
        {"limit": 501},
        {"ranking": "invalid"},
        {"focus": "two words"},
    ],
)
def test_invalid_options(workspace, options):

    db, corpus_id, _ = workspace

    with pytest.raises(ValueError):

        collocation_statistics(
            corpus_id,
            db_path=db,
            **options,
        )
