"""Regression tests for processing provenance compatibility."""

# AI-assisted reproducibility and compatibility tests.

from contextlib import closing

import pytest

from corpusdesk.database import init_db, get_connection

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.concordance import search_concordance
from corpusdesk.lexical import lexical_statistics
from corpusdesk.collocations import collocation_statistics
from corpusdesk.comparison import compare_corpora
from corpusdesk.annotation import annotate_document
from corpusdesk.patterns import search_patterns


@pytest.mark.parametrize(
    "field",
    ["policy_version", "unicode_version"],
)
def test_surface_analysis_provenance(tmp_path, field):

    db = tmp_path / "provenance.db"

    init_db(db)

    corpus_a = create_corpus("Corpus A", db_path=db)
    corpus_b = create_corpus("Corpus B", db_path=db)

    document_id = import_document(
        corpus_a,
        "Text A",
        "Human language.",
        db_path=db,
    )

    import_document(
        corpus_b,
        "Text B",
        "Human cognition.",
        db_path=db,
    )

    # Establish that the compatible document is included.

    assert len(search_concordance(
        corpus_a, "language", db_path=db
    )) == 1

    assert lexical_statistics(
        corpus_a, db_path=db
    )["total_tokens"] == 2

    assert collocation_statistics(
        corpus_a, min_count=1, db_path=db
    )["total_pairs"] == 1

    assert compare_corpora(
        corpus_a, corpus_b, db_path=db
    )["total_a"] == 2

    # Simulate an incompatible processing configuration.

    with closing(get_connection(db)) as connection:
        with connection:

            connection.execute(
                f"""
                UPDATE document_processing
                SET {field} = ?
                WHERE document_id = ?
                """,
                ("incompatible-version", document_id),
            )

    assert search_concordance(
        corpus_a, "language", db_path=db
    ) == []

    assert lexical_statistics(
        corpus_a, db_path=db
    )["total_tokens"] == 0

    assert collocation_statistics(
        corpus_a, min_count=1, db_path=db
    )["total_pairs"] == 0

    comparison = compare_corpora(
        corpus_a, corpus_b, db_path=db
    )

    assert comparison["total_a"] == 0
    assert comparison["total_b"] == 2


@pytest.mark.parametrize(
    "field",
    ["policy_version", "unicode_version"],
)
def test_annotation_provenance(tmp_path, field):

    pytest.importorskip("spacy")
    pytest.importorskip("en_core_web_sm")

    db = tmp_path / "annotation_provenance.db"

    init_db(db)

    corpus_id = create_corpus("Research Corpus", db_path=db)

    document_id = import_document(
        corpus_id,
        "Research Text",
        "Human language matters.",
        engine="spacy",
        db_path=db,
    )

    annotate_document(document_id, db_path=db)

    assert len(search_patterns(
        corpus_id,
        '"language"',
        db_path=db,
    )) == 1

    with closing(get_connection(db)) as connection:
        with connection:

            connection.execute(
                f"""
                UPDATE document_processing
                SET {field} = ?
                WHERE document_id = ?
                """,
                ("incompatible-version", document_id),
            )

    assert search_patterns(
        corpus_id,
        '"language"',
        db_path=db,
    ) == []

    with pytest.raises(ValueError, match="Incompatible"):

        annotate_document(document_id, db_path=db)
