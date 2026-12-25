"""Automatic linguistic annotation and model provenance."""

# AI-assisted implementation of token alignment,
# transactional annotation and model integration.

from contextlib import closing
from functools import lru_cache

import unicodedata

from corpusdesk.corpus import PROCESSING_POLICY_VERSION

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.processing import get_engine_version


MODEL_NAME = "en_core_web_sm"


@lru_cache(maxsize=1)
def get_annotation_pipeline():
    """Load the trained English pipeline once."""

    try:
        import spacy

        return spacy.load(
            MODEL_NAME,
            disable=["ner"],
        )

    except (ImportError, OSError) as exc:

        raise RuntimeError(
            "The English annotation model is unavailable. "
            "Install it using: "
            "python -m spacy download en_core_web_sm"
        ) from exc


def annotate_document(
    document_id,
    db_path=DEFAULT_DB_PATH,
):
    """Annotate an existing spaCy-tokenized document."""

    with closing(get_connection(db_path)) as connection:
        with connection:

            connection.execute("BEGIN IMMEDIATE")

            document = connection.execute(
                """
                SELECT
                    d.content,
                    p.engine,
                    p.engine_version,
                    p.policy_version,
                    p.unicode_version
                FROM documents AS d
                LEFT JOIN document_processing AS p
                    ON d.document_id = p.document_id
                WHERE d.document_id = ?
                """,
                (document_id,),
            ).fetchone()

            if document is None:
                raise ValueError("Document does not exist.")

            if document["engine"] != "spacy":
                raise ValueError(
                    "Automatic annotation requires "
                    "a spaCy-tokenized document."
                )

            version = get_engine_version("spacy")

            if document["engine_version"] != version:
                raise ValueError(
                    "The document was processed with a "
                    "different spaCy version."
                )


            if document["policy_version"] != PROCESSING_POLICY_VERSION:
                raise ValueError(
                    "Incompatible tokenization policy version. "
                    "Reimport the document before annotation."
                )

            if document["unicode_version"] != unicodedata.unidata_version:
                raise ValueError(
                    "Incompatible Unicode version. "
                    "Reimport the document before annotation."
                )

            stored_tokens = connection.execute(
                """
                SELECT
                    token_id,
                    original_form,
                    char_start,
                    char_end
                FROM tokens
                WHERE document_id = ?
                ORDER BY position
                """,
                (document_id,),
            ).fetchall()

            nlp = get_annotation_pipeline()

            analysed = [
                token
                for token in nlp(document["content"])
                if not token.is_space
            ]

            if len(stored_tokens) != len(analysed):
                raise ValueError(
                    "Token alignment failed: "
                    "different token counts."
                )

            annotations = []

            for stored, predicted in zip(
                stored_tokens,
                analysed,
            ):

                start = predicted.idx
                end = start + len(predicted.text)

                if (
                    stored["original_form"] != predicted.text
                    or stored["char_start"] != start
                    or stored["char_end"] != end
                ):
                    raise ValueError(
                        "Token alignment failed at "
                        f"character {start}."
                    )

                if not predicted.pos_ or not predicted.lemma_:
                    raise ValueError(
                        "The model produced incomplete "
                        "linguistic annotations."
                    )

                values = {
                    "auto_pos": predicted.pos_,
                    "auto_lemma": predicted.lemma_,
                    "auto_morph": str(predicted.morph),
                }

                for category, label in values.items():

                    if label:

                        annotations.append((
                            stored["token_id"],
                            category,
                            label,
                        ))

            # Replace only previous automatic annotations.
            # Other annotation categories remain untouched.

            connection.execute(
                """
                DELETE FROM annotations
                WHERE token_id IN (
                    SELECT token_id
                    FROM tokens
                    WHERE document_id = ?
                )
                AND category IN (
                    'auto_pos',
                    'auto_lemma',
                    'auto_morph'
                )
                """,
                (document_id,),
            )

            connection.executemany(
                """
                INSERT INTO annotations (
                    token_id,
                    category,
                    label
                )
                VALUES (?, ?, ?)
                """,
                annotations,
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

                ON CONFLICT(document_id)
                DO UPDATE SET
                    model_name = excluded.model_name,
                    model_version = excluded.model_version,
                    spacy_version = excluded.spacy_version,
                    annotated_at = CURRENT_TIMESTAMP
                """,
                (
                    document_id,
                    MODEL_NAME,
                    nlp.meta["version"],
                    version,
                ),
            )

            return len(analysed)


def get_annotation_provenance(
    document_id,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve the most recent annotation configuration."""

    with closing(get_connection(db_path)) as connection:

        row = connection.execute(
            """
            SELECT *
            FROM document_annotation_runs
            WHERE document_id = ?
            """,
            (document_id,),
        ).fetchone()

        return dict(row) if row else None


def list_annotated_tokens(
    document_id,
    limit=100,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve tokens and their linguistic annotations."""

    if not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("Invalid preview limit.")

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT
                t.position,
                t.original_form,
                v.normalized_form,

                pos.label AS pos,

                lemma.label AS lemma,

                morph.label AS morphology

            FROM tokens AS t

            JOIN vocabulary AS v
                ON t.word_id = v.word_id

            LEFT JOIN annotations AS pos
                ON t.token_id = pos.token_id
                AND pos.category = 'auto_pos'

            LEFT JOIN annotations AS lemma
                ON t.token_id = lemma.token_id
                AND lemma.category = 'auto_lemma'

            LEFT JOIN annotations AS morph
                ON t.token_id = morph.token_id
                AND morph.category = 'auto_morph'

            WHERE t.document_id = ?

            ORDER BY t.position

            LIMIT ?
            """,
            (document_id, limit),
        ).fetchall()

        return [dict(row) for row in rows]
