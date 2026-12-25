"""Keyword-in-context and exact phrase retrieval."""

# AI-assisted design of indexed phrase matching
# and character-aligned context retrieval.

from contextlib import closing

import unicodedata

from corpusdesk.corpus import PROCESSING_POLICY_VERSION

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.processing import (
    process_text,
    get_engine_version,
)


def search_concordance(
    corpus_id,
    query,
    window=5,
    document_id=None,
    engine="custom",
    limit=200,
    db_path=DEFAULT_DB_PATH,
):
    """Retrieve word and phrase matches with surrounding context."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if len(query) > 300:
        raise ValueError("Search query is too long.")

    if not isinstance(window, int) or not 0 <= window <= 30:
        raise ValueError("Context window must be between 0 and 30.")

    if not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("Invalid result limit.")

    query_tokens = process_text(query, engine)

    forms = [
        token.normalized_form
        for token in query_tokens
    ]

    if not forms:
        raise ValueError("Search query contains no tokens.")

    if len(forms) > 20:
        raise ValueError("Search phrases cannot exceed 20 tokens.")

    parameters = {
        "corpus_id": corpus_id,
        "document_id": document_id,
        "engine": engine,
        "engine_version": get_engine_version(engine),
        "policy_version": PROCESSING_POLICY_VERSION,
        "unicode_version": unicodedata.unidata_version,
        "first_form": forms[0],
        "phrase_length": len(forms) - 1,
        "window": window,
        "limit": limit,
    }

    conditions = []

    for offset, form in enumerate(forms[1:], start=1):

        parameter_name = f"form_{offset}"

        parameters[parameter_name] = form

        conditions.append(
            f"""
            AND EXISTS (
                SELECT 1
                FROM tokens AS following
                JOIN vocabulary AS fv
                    ON following.word_id = fv.word_id
                WHERE following.document_id = t.document_id
                  AND following.position = t.position + {offset}
                  AND fv.normalized_form = :{parameter_name}
            )
            """
        )

    phrase_conditions = "\n".join(conditions)

    sql = f"""
        WITH matches AS (
            SELECT
                t.document_id,
                t.position,
                t.char_start AS match_start,
                ending.char_end AS match_end

            FROM vocabulary AS v

            JOIN tokens AS t
                ON v.word_id = t.word_id

            JOIN documents AS d
                ON t.document_id = d.document_id

            JOIN document_processing AS p
                ON d.document_id = p.document_id

            JOIN tokens AS ending
                ON ending.document_id = t.document_id
                AND ending.position =
                    t.position + :phrase_length

            WHERE v.normalized_form = :first_form

              AND d.corpus_id = :corpus_id

              AND p.engine = :engine

              AND p.engine_version = :engine_version
          AND p.policy_version = :policy_version
          AND p.unicode_version = :unicode_version

              AND (
                  :document_id IS NULL
                  OR d.document_id = :document_id
              )

              {phrase_conditions}

            ORDER BY t.document_id, t.position

            LIMIT :limit
        )

        SELECT
            m.document_id,
            d.title,
            m.position,
            m.match_start,
            m.match_end,

            substr(
                d.content,
                left_token.char_start + 1,
                m.match_start - left_token.char_start
            ) AS left_context,

            substr(
                d.content,
                m.match_start + 1,
                m.match_end - m.match_start
            ) AS keyword,

            substr(
                d.content,
                m.match_end + 1,
                right_token.char_end - m.match_end
            ) AS right_context

        FROM matches AS m

        JOIN documents AS d
            ON d.document_id = m.document_id

        JOIN tokens AS left_token
            ON left_token.document_id = m.document_id
            AND left_token.position =
                MAX(1, m.position - :window)

        JOIN tokens AS right_token
            ON right_token.document_id = m.document_id
            AND right_token.position = MIN(
                m.position + :phrase_length + :window,
                (
                    SELECT MAX(position)
                    FROM tokens
                    WHERE document_id = m.document_id
                )
            )

        ORDER BY m.document_id, m.position
    """

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

        return [dict(row) for row in rows]