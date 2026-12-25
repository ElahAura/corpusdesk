"""Tests for symbolic pattern parsing and retrieval."""

# AI-assisted test design for grammar validation
# and controlled grammatical matching.

from contextlib import closing

import pytest

from corpusdesk.database import init_db, get_connection

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.processing import get_engine_version

from corpusdesk.patterns import (
    PatternElement,
    parse_pattern,
    search_patterns,
)


def test_pos_parser():

    assert parse_pattern("ADJ NOUN") == [
        PatternElement("pos", "ADJ"),
        PatternElement("pos", "NOUN"),
    ]


def test_literal_parser():

    assert parse_pattern('"THE" ADJ') == [
        PatternElement("literal", "the"),
        PatternElement("pos", "ADJ"),
    ]


def test_wildcard_parser():

    assert parse_pattern("VERB * NOUN")[1] == (
        PatternElement("wildcard", "*")
    )


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "   ",
        "INVALID",
        "ADJ + NOUN",
        '"unfinished',
        '"the"NOUN',
        '""',
        "NOUN " * 11,
    ],
)
def test_invalid_patterns(pattern):

    with pytest.raises(ValueError):
        parse_pattern(pattern)


@pytest.fixture
def workspace(tmp_path):

    pytest.importorskip("spacy")

    db = tmp_path / "patterns.db"

    init_db(db)

    corpus_id = create_corpus(
        "Pattern Corpus",
        db_path=db,
    )

    document_id = import_document(
        corpus_id,
        "Research Text",
        "The human mind processes complex information.",
        engine="spacy",
        db_path=db,
    )

    tags = [
        "DET",
        "ADJ",
        "NOUN",
        "VERB",
        "ADJ",
        "NOUN",
        "PUNCT",
    ]

    with closing(get_connection(db)) as connection:
        with connection:

            tokens = connection.execute(
                """
                SELECT token_id
                FROM tokens
                WHERE document_id = ?
                ORDER BY position
                """,
                (document_id,),
            ).fetchall()

            assert len(tokens) == len(tags)

            connection.executemany(
                """
                INSERT INTO annotations (
                    token_id,
                    category,
                    label
                )
                VALUES (?, 'auto_pos', ?)
                """,
                [
                    (token["token_id"], tag)
                    for token, tag in zip(tokens, tags)
                ],
            )

            connection.execute(
                """
                INSERT INTO document_annotation_runs (
                    document_id,
                    model_name,
                    model_version,
                    spacy_version
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    document_id,
                    "test_fixture",
                    "1.0",
                    get_engine_version("spacy"),
                ),
            )

    return db, corpus_id, document_id


def test_adjective_noun_pattern(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        db_path=db,
    )

    assert [
        item["keyword"]
        for item in results
    ] == [
        "human mind",
        "complex information",
    ]


def test_literal_and_pos_pattern(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        '"THE" ADJ NOUN',
        db_path=db,
    )

    assert len(results) == 1
    assert results[0]["keyword"] == "The human mind"


def test_wildcard_matching(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "VERB * NOUN",
        db_path=db,
    )

    assert len(results) == 1

    assert results[0]["keyword"] == (
        "processes complex information"
    )


def test_nonconsecutive_pattern(workspace):

    db, corpus_id, _ = workspace

    assert search_patterns(
        corpus_id,
        "DET NOUN",
        db_path=db,
    ) == []


def test_punctuation_exclusion(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "*",
        db_path=db,
    )

    assert len(results) == 6

    assert all(
        result["keyword"] != "."
        for result in results
    )


def test_unannotated_document_exclusion(workspace):

    db, corpus_id, _ = workspace

    import_document(
        corpus_id,
        "Unannotated Text",
        "Complex information.",
        engine="spacy",
        db_path=db,
    )

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        db_path=db,
    )

    assert len(results) == 2


def test_pattern_context(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        window=1,
        db_path=db,
    )

    assert results[0]["left_context"].strip() == "The"
    assert results[0]["right_context"].strip() == "processes"


def test_pos_sequence(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        db_path=db,
    )

    assert results[0]["pos_sequence"] == "ADJ NOUN"


def test_document_filter(workspace):

    db, corpus_id, document_id = workspace

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        document_id=document_id,
        db_path=db,
    )

    assert len(results) == 2

    assert all(
        item["document_id"] == document_id
        for item in results
    )


def test_pattern_result_limit(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "*",
        limit=1,
        db_path=db,
    )

    assert len(results) == 1


def test_zero_context(workspace):

    db, corpus_id, _ = workspace

    results = search_patterns(
        corpus_id,
        "ADJ NOUN",
        window=0,
        db_path=db,
    )

    assert results[0]["left_context"] == ""
    assert results[0]["right_context"] == ""


def test_invalid_context_window(workspace):

    db, corpus_id, _ = workspace

    with pytest.raises(ValueError):

        search_patterns(
            corpus_id,
            "NOUN",
            window=31,
            db_path=db,
        )
