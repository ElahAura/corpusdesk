"""Tests for reference annotation integrity."""

import json

import pytest

from evaluation.reference import (
    align_reference,
    load_reference,
)


def test_reference_alignment():

    spans = align_reference(
        "Language matters.",
        ["Language", "matters", "."],
    )

    assert spans == [(0, 8), (9, 16), (16, 17)]


def test_grammatical_alignment():

    spans = align_reference(
        "We've arrived.",
        ["We", "'ve", "arrived", "."],
    )

    assert spans == [
        (0, 2),
        (2, 5),
        (6, 13),
        (13, 14),
    ]


def test_unicode_alignment():

    spans = align_reference(
        "Cafe\u0301",
        ["Cafe\u0301"],
    )

    assert spans == [(0, 5)]


def test_reference_whitespace():

    spans = align_reference(
        "  Language\tmatters.  ",
        ["Language", "matters", "."],
    )

    assert spans == [(2, 10), (11, 18), (18, 19)]


def test_missing_reference_content():

    with pytest.raises(ValueError, match="cover"):
        align_reference(
            "Language matters.",
            ["Language"],
        )


def test_invalid_reference_token():

    with pytest.raises(ValueError, match="align"):
        align_reference(
            "Language",
            ["Languages"],
        )


def test_empty_reference_token():

    with pytest.raises(ValueError, match="Invalid"):
        align_reference("Language", [""])


def test_whitespace_inside_token():

    with pytest.raises(ValueError, match="whitespace"):
        align_reference(
            "Language matters",
            ["Language matters"],
        )


def make_record():

    return {
        "id": "T001",
        "category": "ordinary",
        "text": "Language matters.",
        "orthographic": ["Language", "matters", "."],
        "grammatical": ["Language", "matters", "."],
    }


def test_reference_loading(tmp_path):

    path = tmp_path / "reference.jsonl"

    record = make_record()

    path.write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    assert load_reference(path) == [record]


def test_duplicate_reference_id(tmp_path):

    path = tmp_path / "reference.jsonl"

    line = json.dumps(make_record())

    path.write_text(
        line + "\n" + line + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_reference(path)


def test_missing_reference_fields(tmp_path):

    path = tmp_path / "reference.jsonl"

    path.write_text('{"id": "T001"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Missing"):
        load_reference(path)


def test_empty_reference_dataset(tmp_path):

    path = tmp_path / "reference.jsonl"

    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_reference(path)
from evaluation.metrics import (
    boundary_positions,
    calculate_scores,
)

from evaluation.evaluate import evaluate_engine


def test_internal_boundaries():

    spans = [
        (0, 2),
        (2, 5),
        (6, 10),
        (10, 11),
    ]

    assert boundary_positions(spans) == {2, 10}


def test_whitespace_boundary_exclusion():

    spans = [(0, 8), (9, 16)]

    assert boundary_positions(spans) == set()


def test_perfect_scores():

    scores = calculate_scores(
        {1, 2, 3},
        {1, 2, 3},
    )

    assert scores.precision == 1.0
    assert scores.recall == 1.0
    assert scores.f1 == 1.0


def test_partial_agreement():

    scores = calculate_scores(
        {1, 2, 3, 4},
        {2, 3, 5},
    )

    assert scores.true_positives == 2
    assert scores.false_positives == 2
    assert scores.false_negatives == 1

    assert scores.precision == pytest.approx(0.5)
    assert scores.recall == pytest.approx(2 / 3)
    assert scores.f1 == pytest.approx(4 / 7)


def test_no_agreement():

    scores = calculate_scores(
        {1, 2},
        {3, 4},
    )

    assert scores.f1 == 0.0


def test_empty_boundary_sets():

    scores = calculate_scores(set(), set())

    assert scores.precision == 1.0
    assert scores.recall == 1.0
    assert scores.f1 == 1.0


def test_missing_predictions():

    scores = calculate_scores(set(), {1, 2})

    assert scores.false_negatives == 2
    assert scores.f1 == 0.0


def test_unnecessary_predictions():

    scores = calculate_scores({1, 2}, set())

    assert scores.false_positives == 2
    assert scores.f1 == 0.0


def test_exact_span_comparison():

    scores = calculate_scores(
        {(0, 2), (2, 5), (6, 10)},
        {(0, 5), (6, 10)},
    )

    assert scores.true_positives == 1
    assert scores.false_positives == 2
    assert scores.false_negatives == 1

    assert scores.f1 == pytest.approx(0.4)


def test_evaluation_across_records():

    records = [
        {
            "id": record_id,
            "category": "contraction",
            "text": "don't",
            "orthographic": ["don't"],
            "grammatical": ["do", "n't"],
        }
        for record_id in ("T001", "T002")
    ]

    result = evaluate_engine(records, "custom")

    orthographic = result["conventions"]["orthographic"]
    grammatical = result["conventions"]["grammatical"]

    assert orthographic["exact_sentence_agreement"] == 1.0

    assert grammatical["exact_sentence_agreement"] == 0.0

    assert (
        grammatical["boundary_scores"]["false_negatives"]
        == 2
    )


def test_empty_evaluation():

    with pytest.raises(ValueError, match="empty"):
        evaluate_engine([], "custom")