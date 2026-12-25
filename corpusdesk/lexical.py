"""Lexical frequency and vocabulary analysis."""

# AI-assisted implementation of SQL aggregation
# and corpus-level statistical calculations.

from contextlib import closing

import unicodedata

from corpusdesk.corpus import PROCESSING_POLICY_VERSION

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.processing import get_engine_version


def lexical_statistics(
    corpus_id,
    engine="custom",
    document_id=None,
    limit=100,
    db_path=DEFAULT_DB_PATH,
):
    """Calculate lexical statistics for a selected corpus."""

    if not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("Result limit must be between 1 and 500.")

    parameters = {
        "corpus_id": corpus_id,
        "engine": engine,
        "engine_version": get_engine_version(engine),
        "policy_version": PROCESSING_POLICY_VERSION,
        "unicode_version": unicodedata.unidata_version,
        "document_id": document_id,
    }

    sql = """
        SELECT
            v.normalized_form AS word,

            COUNT(*) AS frequency,

            COUNT(DISTINCT t.document_id)
                AS document_frequency

        FROM tokens AS t

        JOIN vocabulary AS v
            ON t.word_id = v.word_id

        JOIN documents AS d
            ON t.document_id = d.document_id

        JOIN document_processing AS p
            ON d.document_id = p.document_id

        WHERE d.corpus_id = :corpus_id

          AND t.token_kind = 'word'

          AND p.engine = :engine

          AND p.engine_version = :engine_version
          AND p.policy_version = :policy_version
          AND p.unicode_version = :unicode_version

          AND (
              :document_id IS NULL
              OR d.document_id = :document_id
          )

        GROUP BY v.word_id

        ORDER BY frequency DESC, word ASC
    """

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    total_tokens = sum(
        row["frequency"] for row in rows
    )

    total_types = len(rows)

    hapax_count = sum(
        1 for row in rows
        if row["frequency"] == 1
    )

    ttr = (
        total_types / total_tokens
        if total_tokens
        else 0.0
    )

    frequencies = []

    for rank, row in enumerate(rows[:limit], start=1):

        frequency = row["frequency"]

        relative_frequency = (
            frequency / total_tokens
            if total_tokens
            else 0.0
        )

        frequencies.append({
            "rank": rank,
            "word": row["word"],
            "frequency": frequency,
            "relative_frequency": relative_frequency,
            "per_million": relative_frequency * 1_000_000,
            "document_frequency": row["document_frequency"],
        })

    return {
        "total_tokens": total_tokens,
        "total_types": total_types,
        "type_token_ratio": ttr,
        "hapax_count": hapax_count,
        "hapax_ratio": (
            hapax_count / total_types
            if total_types
            else 0.0
        ),
        "frequencies": frequencies,
        "engine": engine,
    }