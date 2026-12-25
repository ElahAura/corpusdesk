"""Tests for researcher-defined annotations."""

# AI-assisted annotation integrity tests.

from contextlib import closing

import pytest

from corpusdesk.database import init_db, get_connection

from corpusdesk.corpus import (
    create_corpus,
    import_document,
)

from corpusdesk.manual import (
    edit_manual_annotation,
    list_manual_annotations,
)


@pytest.fixture
def workspace(tmp_path):

    db = tmp_path / "manual.db"

    init_db(db)

    corpus_id = create_corpus(
        "Research Corpus",
        db_path=db,
    )

    document_id = import_document(
        corpus_id,
        "Research Text",
        "Language matters.",
        db_path=db,
    )

    return db, document_id


def test_manual_annotation_creation(workspace):

    db, document_id = workspace

    edit_manual_annotation(
        document_id,
        1,
        "semantics",
        "abstract concept",
        "Research note",
        db_path=db,
    )

    result = list_manual_annotations(document_id, db)

    assert len(result) == 1
    assert result[0]["original_form"] == "Language"
    assert result[0]["category"] == "semantics"
    assert result[0]["label"] == "abstract concept"
    assert result[0]["note"] == "Research note"


def test_manual_annotation_update(workspace):

    db, document_id = workspace

    for label in ("First", "Updated"):

        edit_manual_annotation(
            document_id,
            1,
            "semantics",
            label,
            db_path=db,
        )

    result = list_manual_annotations(document_id, db)

    assert len(result) == 1
    assert result[0]["label"] == "Updated"


def test_manual_annotation_deletion(workspace):

    db, document_id = workspace

    edit_manual_annotation(
        document_id,
        1,
        "semantics",
        "abstract",
        db_path=db,
    )

    edit_manual_annotation(
        document_id,
        1,
        "semantics",
        action="delete",
        db_path=db,
    )

    assert list_manual_annotations(document_id, db) == []


def test_invalid_token_position(workspace):

    db, document_id = workspace

    with pytest.raises(ValueError):

        edit_manual_annotation(
            document_id,
            999,
            "semantics",
            "abstract",
            db_path=db,
        )


def test_invalid_category(workspace):

    db, document_id = workspace

    with pytest.raises(ValueError):

        edit_manual_annotation(
            document_id,
            1,
            "invalid category!",
            "abstract",
            db_path=db,
        )


def test_automatic_annotation_preserved(workspace):

    db, document_id = workspace

    with closing(get_connection(db)) as connection:
        with connection:

            token_id = connection.execute(
                """
                SELECT token_id
                FROM tokens
                WHERE document_id = ?
                  AND position = 1
                """,
                (document_id,),
            ).fetchone()[0]

            connection.execute(
                """
                INSERT INTO annotations (
                    token_id, category, label
                )
                VALUES (?, 'auto_pos', 'NOUN')
                """,
                (token_id,),
            )

    edit_manual_annotation(
        document_id,
        1,
        "pos",
        "Researcher classification",
        db_path=db,
    )

    with closing(get_connection(db)) as connection:

        rows = connection.execute(
            """
            SELECT category, label
            FROM annotations
            WHERE token_id = ?
            """,
            (token_id,),
        ).fetchall()

    assert {
        row["category"]: row["label"]
        for row in rows
    } == {
        "auto_pos": "NOUN",
        "manual_pos": "Researcher classification",
    }
