"""Symbolic grammatical pattern parsing and retrieval."""

# AI-assisted design of the query grammar, parser,
# and parameterized relational matching algorithm.

import re

from contextlib import closing
from dataclasses import dataclass
from typing import Literal

import unicodedata

from corpusdesk.corpus import PROCESSING_POLICY_VERSION

from corpusdesk.database import (
    DEFAULT_DB_PATH,
    get_connection,
)

from corpusdesk.tokenizer import normalize_form


POS_TAGS = frozenset({
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
})

MAX_PATTERN_LENGTH = 10

ELEMENT = r'(?:"[^"\s]+"|\*|[A-Z]+)'

PATTERN_GRAMMAR = re.compile(
    rf"{ELEMENT}(?:\s+{ELEMENT})*"
)


@dataclass(frozen=True, slots=True)
class PatternElement:

    kind: Literal["pos", "literal", "wildcard"]

    value: str


def parse_pattern(pattern: str) -> list[PatternElement]:
    """Convert a symbolic query into validated elements."""

    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("Pattern cannot be empty.")

    if len(pattern) > 300:
        raise ValueError("Pattern is too long.")

    pattern = pattern.strip()

    if not PATTERN_GRAMMAR.fullmatch(pattern):
        raise ValueError(
            'Invalid pattern syntax. Use POS tags, '
            'quoted words, or *.'
        )

    elements = []

    for item in re.findall(ELEMENT, pattern):

        if item == "*":

            elements.append(
                PatternElement("wildcard", "*")
            )

        elif item.startswith('"'):

            elements.append(
                PatternElement(
                    "literal",
                    normalize_form(item[1:-1]),
                )
            )

        else:

            if item not in POS_TAGS:
                raise ValueError(
                    f"Unsupported POS tag: {item}"
                )

            elements.append(
                PatternElement("pos", item)
            )

    if len(elements) > MAX_PATTERN_LENGTH:
        raise ValueError(
            "Patterns cannot exceed 10 elements."
        )

    return elements


def search_patterns(
    corpus_id,
    pattern,
    window=5,
    document_id=None,
    limit=200,
    db_path=DEFAULT_DB_PATH,
):
    """Find consecutive annotated token sequences."""

    elements = parse_pattern(pattern)

    if not isinstance(window, int) or not 0 <= window <= 30:
        raise ValueError("Context window must be between 0 and 30.")

    if not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("Invalid result limit.")

    parameters = {
        "corpus_id": corpus_id,
        "policy_version": PROCESSING_POLICY_VERSION,
        "unicode_version": unicodedata.unidata_version,
        "document_id": document_id,
        "window": window,
        "limit": limit,
        "offset": len(elements) - 1,
    }

    joins = []
    conditions = []
    pos_columns = []

    for index, element in enumerate(elements):

        token_alias = f"t{index}"
        annotation_alias = f"a{index}"

        if index > 0:

            joins.append(f"""
                JOIN tokens AS {token_alias}
                    ON {token_alias}.document_id = t0.document_id
                    AND {token_alias}.position =
                        t0.position + {index}
            """)

        joins.append(f"""
            JOIN annotations AS {annotation_alias}
                ON {annotation_alias}.token_id =
                    {token_alias}.token_id
                AND {annotation_alias}.category = 'auto_pos'
        """)

        conditions.append(
            f"{annotation_alias}.label NOT IN ('PUNCT', 'SPACE')"
        )

        pos_columns.append(
            f"{annotation_alias}.label"
        )

        parameter_name = f"element_{index}"

        if element.kind == "pos":

            conditions.append(
                f"{annotation_alias}.label = :{parameter_name}"
            )

            parameters[parameter_name] = element.value

        elif element.kind == "literal":

            vocabulary_alias = f"v{index}"

            joins.append(f"""
                JOIN vocabulary AS {vocabulary_alias}
                    ON {vocabulary_alias}.word_id =
                        {token_alias}.word_id
            """)

            conditions.append(
                f"{vocabulary_alias}.normalized_form = "
                f":{parameter_name}"
            )

            parameters[parameter_name] = element.value

    join_sql = "\n".join(joins)

    condition_sql = " AND ".join(conditions)

    pos_sequence = " || ' ' || ".join(pos_columns)

    last_alias = f"t{len(elements) - 1}"

    sql = f"""
        WITH matches AS (

            SELECT
                t0.document_id,
                t0.position,
                t0.char_start AS match_start,
                {last_alias}.char_end AS match_end,
                {pos_sequence} AS pos_sequence,
                r.model_name,
                r.model_version

            FROM tokens AS t0

            JOIN documents AS d
                ON t0.document_id = d.document_id

            JOIN document_processing AS p
                ON d.document_id = p.document_id

            JOIN document_annotation_runs AS r
                ON d.document_id = r.document_id
                AND r.spacy_version = p.engine_version

            {join_sql}

            WHERE d.corpus_id = :corpus_id

              AND p.engine = 'spacy'
              AND p.policy_version = :policy_version
              AND p.unicode_version = :unicode_version

              AND (
                  :document_id IS NULL
                  OR d.document_id = :document_id
              )

              AND {condition_sql}

            ORDER BY t0.document_id, t0.position

            LIMIT :limit
        )

        SELECT
            m.document_id,
            d.title,
            m.position,
            m.match_start,
            m.match_end,
            m.pos_sequence,
            m.model_name,
            m.model_version,

            substr(
                d.content,
                l.char_start + 1,
                m.match_start - l.char_start
            ) AS left_context,

            substr(
                d.content,
                m.match_start + 1,
                m.match_end - m.match_start
            ) AS keyword,

            substr(
                d.content,
                m.match_end + 1,
                r.char_end - m.match_end
            ) AS right_context

        FROM matches AS m

        JOIN documents AS d
            ON m.document_id = d.document_id

        JOIN tokens AS l
            ON l.document_id = m.document_id
            AND l.position = MAX(
                1, m.position - :window
            )

        JOIN tokens AS r
            ON r.document_id = m.document_id
            AND r.position = MIN(
                m.position + :offset + :window,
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
