"""Comparative lexical analysis of two corpora."""

# AI-assisted implementation of comparative frequency
# calculations and vocabulary overlap measures.

from contextlib import closing
import unicodedata

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.corpus import PROCESSING_POLICY_VERSION

from corpusdesk.processing import get_engine_version


def compare_corpora(
    corpus_a,
    corpus_b,
    engine="custom",
    limit=100,
    db_path=DEFAULT_DB_PATH,
):
    """Compare two corpora using compatible word tokens."""

    if corpus_a == corpus_b:
        raise ValueError("Select two different corpora.")

    if engine not in {"custom", "spacy"}:
        raise ValueError("Unsupported processing engine.")

    if not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("Result limit must be between 1 and 500.")

    parameters = {
        "corpus_a": corpus_a,
        "corpus_b": corpus_b,
        "engine": engine,
        "engine_version": get_engine_version(engine),
        "policy_version": PROCESSING_POLICY_VERSION,
        "unicode_version": unicodedata.unidata_version,
    }

    sql = """
        SELECT
            d.corpus_id,
            v.normalized_form AS word,
            COUNT(*) AS frequency

        FROM tokens AS t

        JOIN vocabulary AS v
            ON t.word_id = v.word_id

        JOIN documents AS d
            ON t.document_id = d.document_id

        JOIN document_processing AS p
            ON p.document_id = d.document_id

        WHERE d.corpus_id IN (:corpus_a, :corpus_b)

          AND t.token_kind = 'word'

          AND p.engine = :engine
          AND p.engine_version = :engine_version
          AND p.policy_version = :policy_version
          AND p.unicode_version = :unicode_version

        GROUP BY d.corpus_id, v.word_id
    """

    with closing(get_connection(db_path)) as connection:

        existing = connection.execute(
            """
            SELECT corpus_id
            FROM corpora
            WHERE corpus_id IN (?, ?)
            """,
            (corpus_a, corpus_b),
        ).fetchall()

        if len(existing) != 2:
            raise ValueError("One or both corpora do not exist.")

        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    counts_a = {}
    counts_b = {}

    for row in rows:

        target = (
            counts_a
            if row["corpus_id"] == corpus_a
            else counts_b
        )

        target[row["word"]] = row["frequency"]

    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())

    vocabulary_a = set(counts_a)
    vocabulary_b = set(counts_b)

    shared = vocabulary_a & vocabulary_b
    union = vocabulary_a | vocabulary_b

    only_a = vocabulary_a - vocabulary_b
    only_b = vocabulary_b - vocabulary_a

    comparable = total_a > 0 and total_b > 0

    results = []

    for word in union:

        count_a = counts_a.get(word, 0)
        count_b = counts_b.get(word, 0)

        rate_a = (
            count_a / total_a * 1_000_000
            if total_a else None
        )

        rate_b = (
            count_b / total_b * 1_000_000
            if total_b else None
        )

        difference = (
            rate_a - rate_b
            if comparable else None
        )

        results.append({
            "word": word,
            "count_a": count_a,
            "count_b": count_b,
            "rate_a": rate_a,
            "rate_b": rate_b,
            "difference": difference,
        })

    results.sort(key=lambda item: (
        -abs(item["difference"] or 0),
        -(item["count_a"] + item["count_b"]),
        item["word"],
    ))

    return {
        "engine": engine,
        "total_a": total_a,
        "total_b": total_b,
        "types_a": len(vocabulary_a),
        "types_b": len(vocabulary_b),
        "shared_types": len(shared),
        "exclusive_a": len(only_a),
        "exclusive_b": len(only_b),
        "union_types": len(union),
        "jaccard": (
            len(shared) / len(union)
            if union else None
        ),
        "comparable": comparable,
        "words": results[:limit],
    }
