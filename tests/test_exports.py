"""Tests for CSV serialization and spreadsheet safety."""

# AI-assisted export regression tests.

import csv
from io import StringIO

from corpusdesk.exports import (
    csv_download,
    spreadsheet_safe,
)


def test_csv_serialization():

    response = csv_download(
        [
            {
                "word": "café",
                "frequency": 3,
                "context": 'The café, called "Paris".',
            }
        ],
        ["word", "frequency", "context"],
        "results.csv",
    )

    rows = list(csv.reader(
        StringIO(response.get_data(as_text=True))
    ))

    assert rows == [
        ["word", "frequency", "context"],
        ["café", "3", 'The café, called "Paris".'],
    ]

    assert response.mimetype == "text/csv"

    assert response.headers["Content-Disposition"] == (
        'attachment; filename="results.csv"'
    )


def test_spreadsheet_formula_protection():

    assert spreadsheet_safe("=1+1") == "'=1+1"
    assert spreadsheet_safe("@example") == "'@example"
    assert spreadsheet_safe("  +123") == "'  +123"

    assert spreadsheet_safe(-3.5) == -3.5
    assert spreadsheet_safe("language") == "language"
