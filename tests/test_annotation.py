"""Tests for linguistic annotation and alignment integrity."""

# AI-assisted annotation integrity and regression tests.

from contextlib import closing

import pytest

from corpusdesk.database import init_db, get_connection

from corpusdesk.corpus import (
    create_corpus,
    import_document,
    delete_document,
)

from corpusdesk.annotation import (
    annotate_document,
    get_annotation_provenance,
    list_annotated_tokens,
)


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "annotation.db"

    init_db(db)

    corpus_id = create_corpus(
        "Annotation Corpus",
        db_path=db,
    )

    return db, corpus_id


@pytest.fixture
def annotated_workspace(workspace):

    pytest.importorskip("spacy")
    pytest.importorskip("en_core_web_sm")

    db, corpus_id = workspace

    document_id = import_document(
        corpus_id,
        "Research Text",
        "Researchers investigated linguistic patterns.",
        engine="spacy",
        db_path=db,
    )

    return db, document_id


def test_custom_document_rejected(workspace):

    db, corpus_id = workspace

    document_id = import_document(
        corpus_id,
        "Custom Text",
        "Language matters.",
        db_path=db,
    )

    with pytest.raises(ValueError, match="spaCy"):

        annotate_document(document_id, db)


def test_missing_document(workspace):

    db, _ = workspace

    with pytest.raises(ValueError, match="does not exist"):

        annotate_document(999, db)


def test_annotation_generation(annotated_workspace):

    db, document_id = annotated_workspace

    assert annotate_document(document_id, db) == 5

    tokens = list_annotated_tokens(
        document_id,
        db_path=db,
    )

    assert len(tokens) == 5

    assert all(
        token["pos"] and token["lemma"]
        for token in tokens
    )


def test_annotation_provenance(annotated_workspace):

    db, document_id = annotated_workspace

    annotate_document(document_id, db)

    provenance = get_annotation_provenance(
        document_id,
        db,
    )

    assert provenance["model_name"] == "en_core_web_sm"
    assert provenance["model_version"]
    assert provenance["spacy_version"]


def test_repeat_annotation(annotated_workspace):

    db, document_id = annotated_workspace

    annotate_document(document_id, db)

    first = list_annotated_tokens(
        document_id,
        db_path=db,
    )

    annotate_document(document_id, db)

    second = list_annotated_tokens(
        document_id,
        db_path=db,
    )

    assert first == second


def test_alignment_error(annotated_workspace):

    db, document_id = annotated_workspace

    with closing(get_connection(db)) as connection:
        with connection:

            connection.execute(
                """
                UPDATE tokens
                SET char_end = char_end + 1
                WHERE document_id = ?
                  AND position = 1
                """,
                (document_id,),
            )

    with pytest.raises(ValueError, match="alignment"):

        annotate_document(document_id, db)

    assert get_annotation_provenance(
        document_id,
        db,
    ) is None

    with closing(get_connection(db)) as connection:

        assert connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0] == 0


def test_annotation_preserves_other_categories(
    annotated_workspace,
):

    db, document_id = annotated_workspace

    with closing(get_connection(db)) as connection:
        with connection:

            token_id = connection.execute(
                """
                SELECT token_id
                FROM tokens
                WHERE document_id = ?
                ORDER BY position
                LIMIT 1
                """,
                (document_id,),
            ).fetchone()[0]

            connection.execute(
                """
                INSERT INTO annotations (
                    token_id,
                    category,
                    label
                )
                VALUES (?, 'manual_note', 'Important')
                """,
                (token_id,),
            )

    annotate_document(document_id, db)
    annotate_document(document_id, db)

    with closing(get_connection(db)) as connection:

        row = connection.execute(
            """
            SELECT label
            FROM annotations
            WHERE token_id = ?
              AND category = 'manual_note'
            """,
            (token_id,),
        ).fetchone()

        assert row["label"] == "Important"


def test_annotation_cascade_deletion(
    annotated_workspace,
):

    db, document_id = annotated_workspace

    annotate_document(document_id, db)

    assert delete_document(document_id, db)

    assert get_annotation_provenance(
        document_id,
        db,
    ) is None

    with closing(get_connection(db)) as connection:

        assert connection.execute(
            "SELECT COUNT(*) FROM annotations"
        ).fetchone()[0] == 0
