"""Adjacent-word collocation analysis and PMI."""

# AI-assisted design of pair extraction, positional
# marginal distributions and association scoring.

from collections import Counter
from contextlib import closing
from math import log2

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


def collocation_statistics(
    corpus_id,
    engine="custom",
    document_id=None,
    focus="",
    min_count=2,
    ranking="pmi",
    limit=100,
    db_path=DEFAULT_DB_PATH,
):
    """Calculate ordered adjacent-word associations."""

    if not isinstance(min_count, int) or min_count < 1:
        raise ValueError("Minimum frequency must be positive.")

    if not isinstance(limit, int) or not 1 <= limit <= 500:
        raise ValueError("Result limit must be between 1 and 500.")

    if ranking not in {"pmi", "frequency"}:
        raise ValueError("Unsupported ranking method.")

    if not isinstance(focus, str) or len(focus) > 300:
        raise ValueError("Invalid focus word.")

    focus = focus.strip()

    if focus:
        tokens = process_text(focus, engine)

        if len(tokens) != 1 or tokens[0].token_kind != "word":
            raise ValueError(
                "The focus must be one word token "
                "under the selected tokenizer."
            )

        focus = tokens[0].normalized_form

    parameters = {
        "corpus_id": corpus_id,
        "document_id": document_id,
        "engine": engine,
        "engine_version": get_engine_version(engine),
        "policy_version": PROCESSING_POLICY_VERSION,
        "unicode_version": unicodedata.unidata_version,
    }

    sql = """
        SELECT
            lv.normalized_form AS left_word,
            rv.normalized_form AS right_word,
            COUNT(*) AS frequency

        FROM tokens AS l

        JOIN tokens AS r
            ON r.document_id = l.document_id
            AND r.position = l.position + 1

        JOIN vocabulary AS lv
            ON lv.word_id = l.word_id

        JOIN vocabulary AS rv
            ON rv.word_id = r.word_id

        JOIN documents AS d
            ON d.document_id = l.document_id

        JOIN document_processing AS p
            ON p.document_id = d.document_id

        WHERE d.corpus_id = :corpus_id

          AND l.token_kind = 'word'
          AND r.token_kind = 'word'

          AND p.engine = :engine
          AND p.engine_version = :engine_version
          AND p.policy_version = :policy_version
          AND p.unicode_version = :unicode_version

          AND (
              :document_id IS NULL
              OR d.document_id = :document_id
          )

        GROUP BY l.word_id, r.word_id
    """

    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            sql,
            parameters,
        ).fetchall()

    left_counts = Counter()
    right_counts = Counter()

    total_pairs = 0

    for row in rows:

        count = row["frequency"]

        left_counts[row["left_word"]] += count
        right_counts[row["right_word"]] += count

        total_pairs += count

    results = []

    for row in rows:

        left = row["left_word"]
        right = row["right_word"]
        count = row["frequency"]

        if count < min_count:
            continue

        if focus and focus not in (left, right):
            continue

        expected = (
            left_counts[left]
            * right_counts[right]
            / total_pairs
        )

        pmi = log2(count / expected)

        results.append({
            "left_word": left,
            "right_word": right,
            "frequency": count,
            "left_count": left_counts[left],
            "right_count": right_counts[right],
            "expected_count": expected,
            "relative_frequency": count / total_pairs,
            "per_million": count / total_pairs * 1_000_000,
            "pmi": pmi,
        })

    if ranking == "pmi":

        results.sort(key=lambda item: (
            -item["pmi"],
            -item["frequency"],
            item["left_word"],
            item["right_word"],
        ))

    else:

        results.sort(key=lambda item: (
            -item["frequency"],
            -item["pmi"],
            item["left_word"],
            item["right_word"],
        ))

    return {
        "engine": engine,
        "total_pairs": total_pairs,
        "unique_pairs": len(rows),
        "eligible_pairs": len(results),
        "collocations": results[:limit],
    }
