"""Corpus management and document import services."""

import unicodedata

from contextlib import closing

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.processing import (
    process_text,
    get_engine_version,
)


PROCESSING_POLICY_VERSION = "1.0.0"


def require_text(value: str, field: str) -> str:
    """Validate required text metadata."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty.")

    if "\x00" in value:
        raise ValueError(f"{field} contains a null character.")

    return value.strip()


def create_corpus(
    name,
    description=None,
    db_path=DEFAULT_DB_PATH,
):
    """Create a corpus and return its identifier."""

    name = require_text(name, "Corpus name")

    with closing(get_connection(db_path)) as connection:
        with connection:

            cursor = connection.execute(
                """
                INSERT INTO corpora (name, description)
                VALUES (?, ?)
                """,
                (name, description),
            )

            return cursor.lastrowid


def list_corpora(db_path=DEFAULT_DB_PATH):
    """Return corpora and their document counts."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT
                c.*,
                COUNT(d.document_id) AS document_count
            FROM corpora AS c
            LEFT JOIN documents AS d
                ON c.corpus_id = d.corpus_id
            GROUP BY c.corpus_id
            ORDER BY c.corpus_id
            """
        ).fetchall()

        return [dict(row) for row in rows]


def update_corpus(
    corpus_id,
    name,
    description=None,
    db_path=DEFAULT_DB_PATH,
):
    """Update corpus metadata."""

    name = require_text(name, "Corpus name")

    with closing(get_connection(db_path)) as connection:
        with connection:

            cursor = connection.execute(
                """
                UPDATE corpora
                SET name = ?, description = ?
                WHERE corpus_id = ?
                """,
                (name, description, corpus_id),
            )

            return cursor.rowcount > 0


def delete_corpus(
    corpus_id,
    db_path=DEFAULT_DB_PATH,
):
    """Delete a corpus and its dependent documents."""

    with closing(get_connection(db_path)) as connection:
        with connection:

            cursor = connection.execute(
                """
                DELETE FROM corpora
                WHERE corpus_id = ?
                """,
                (corpus_id,),
            )

            return cursor.rowcount > 0
# AI-assisted design and implementation of transactional
# document import and vocabulary deduplication.

def import_document(
    corpus_id,
    title,
    content,
    author=None,
    genre=None,
    source=None,
    engine="custom",
    db_path=DEFAULT_DB_PATH,
):
    """Import, process and store a complete document."""

    title = require_text(title, "Document title")

    # Validate content without modifying its original form.
    require_text(content, "Document content")

    tokens = process_text(content, engine)

    engine_version = get_engine_version(engine)

    with closing(get_connection(db_path)) as connection:
        with connection:

            corpus = connection.execute(
                """
                SELECT corpus_id
                FROM corpora
                WHERE corpus_id = ?
                """,
                (corpus_id,),
            ).fetchone()

            if corpus is None:
                raise ValueError("Corpus does not exist.")

            cursor = connection.execute(
                """
                INSERT INTO documents (
                    corpus_id,
                    title,
                    author,
                    genre,
                    source,
                    content
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    corpus_id,
                    title,
                    author,
                    genre,
                    source,
                    content,
                ),
            )

            document_id = cursor.lastrowid

            connection.execute(
                """
                INSERT INTO document_processing (
                    document_id,
                    engine,
                    engine_version,
                    policy_version,
                    unicode_version
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    engine,
                    engine_version,
                    PROCESSING_POLICY_VERSION,
                    unicodedata.unidata_version,
                ),
            )

            vocabulary = {}

            for token in tokens:

                normalized = token.normalized_form

                if normalized not in vocabulary:

                    connection.execute(
                        """
                        INSERT INTO vocabulary (
                            normalized_form
                        )
                        VALUES (?)
                        ON CONFLICT(normalized_form)
                        DO NOTHING
                        """,
                        (normalized,),
                    )

                    row = connection.execute(
                        """
                        SELECT word_id
                        FROM vocabulary
                        WHERE normalized_form = ?
                        """,
                        (normalized,),
                    ).fetchone()

                    vocabulary[normalized] = row["word_id"]

            connection.executemany(
                """
                INSERT INTO tokens (
                    document_id,
                    word_id,
                    position,
                    original_form,
                    token_kind,
                    char_start,
                    char_end
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        document_id,
                        vocabulary[token.normalized_form],
                        token.position,
                        token.original_form,
                        token.token_kind,
                        token.char_start,
                        token.char_end,
                    )
                    for token in tokens
                ),
            )

            return document_id
def list_documents(
    corpus_id,
    db_path=DEFAULT_DB_PATH,
):
    """Return documents belonging to a corpus."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT
                d.document_id,
                d.corpus_id,
                d.title,
                d.author,
                d.genre,
                d.source,
                d.created_at,
                p.engine,
                p.engine_version,
                COUNT(t.token_id) AS token_count
            FROM documents AS d

            LEFT JOIN document_processing AS p
                ON d.document_id = p.document_id

            LEFT JOIN tokens AS t
                ON d.document_id = t.document_id

            WHERE d.corpus_id = ?

            GROUP BY d.document_id

            ORDER BY d.document_id
            """,
            (corpus_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def get_document(
    document_id,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve an individual document and its metadata."""

    with closing(get_connection(db_path)) as connection:

        row = connection.execute(
            """
            SELECT
                d.*,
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

        return dict(row) if row else None


def delete_document(
    document_id,
    db_path=DEFAULT_DB_PATH,
):
    """Delete a document and its dependent records."""

    with closing(get_connection(db_path)) as connection:
        with connection:

            cursor = connection.execute(
                """
                DELETE FROM documents
                WHERE document_id = ?
                """,
                (document_id,),
            )

            return cursor.rowcount > 0
def get_corpus(corpus_id, db_path=DEFAULT_DB_PATH):
    """Retrieve an individual corpus."""

    with closing(get_connection(db_path)) as connection:

        row = connection.execute(
            """
            SELECT *
            FROM corpora
            WHERE corpus_id = ?
            """,
            (corpus_id,),
        ).fetchone()

        return dict(row) if row else None


def list_document_tokens(
    document_id,
    limit=100,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve an ordered preview of document tokens."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT
                t.position,
                t.original_form,
                v.normalized_form,
                t.token_kind,
                t.char_start,
                t.char_end
            FROM tokens AS t
            JOIN vocabulary AS v
                ON t.word_id = v.word_id
            WHERE t.document_id = ?
            ORDER BY t.position
            LIMIT ?
            """,
            (document_id, limit),
        ).fetchall()

        return [dict(row) for row in rows]