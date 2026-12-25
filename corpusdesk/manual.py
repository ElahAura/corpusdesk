"""Researcher-defined linguistic annotations."""

# AI-assisted validation and transactional annotation storage.

import re
from contextlib import closing

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)


def edit_manual_annotation(
    document_id,
    position,
    category,
    label="",
    note="",
    action="save",
    db_path=DEFAULT_DB_PATH,
):
    """Save or remove one researcher-defined annotation."""

    category = category.strip().lower()
    label = label.strip()
    note = note.strip()

    if not isinstance(position, int) or position < 1:
        raise ValueError("Invalid token position.")

    if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", category):
        raise ValueError(
            "Use a category containing letters, "
            "numbers or underscores."
        )

    if action not in {"save", "delete"}:
        raise ValueError("Unsupported annotation action.")

    if action == "save" and not 1 <= len(label) <= 200:
        raise ValueError("Label must contain 1–200 characters.")

    if len(note) > 2000:
        raise ValueError("Note cannot exceed 2000 characters.")

    category = "manual_" + category

    with closing(get_connection(db_path)) as connection:
        with connection:

            token = connection.execute(
                """
                SELECT token_id
                FROM tokens
                WHERE document_id = ?
                  AND position = ?
                """,
                (document_id, position),
            ).fetchone()

            if token is None:
                raise ValueError("Token does not exist.")

            token_id = token["token_id"]

            if action == "delete":

                connection.execute(
                    """
                    DELETE FROM annotations
                    WHERE token_id = ?
                      AND category = ?
                    """,
                    (token_id, category),
                )

            else:

                connection.execute(
                    """
                    INSERT INTO annotations (
                        token_id,
                        category,
                        label,
                        note
                    )
                    VALUES (?, ?, ?, ?)

                    ON CONFLICT(token_id, category)
                    DO UPDATE SET
                        label = excluded.label,
                        note = excluded.note
                    """,
                    (token_id, category, label, note),
                )


def list_manual_annotations(
    document_id,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve researcher-defined annotations."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT
                t.position,
                t.original_form,
                substr(a.category, 8) AS category,
                a.label,
                a.note
            FROM annotations AS a

            JOIN tokens AS t
                ON a.token_id = t.token_id

            WHERE t.document_id = ?
              AND substr(a.category, 1, 7) = 'manual_'

            ORDER BY t.position, a.category
            """,
            (document_id,),
        ).fetchall()

        return [dict(row) for row in rows]
