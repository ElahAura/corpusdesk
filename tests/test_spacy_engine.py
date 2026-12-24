"""Integration tests for the optional spaCy engine."""


import pytest

from corpusdesk.tokenizer import Token, validate_tokens

from corpusdesk.processing import (
    process_text,
    get_engine_version,
)


def test_custom_engine():
    tokens = process_text("Language matters.", "custom")

    assert [token.original_form for token in tokens] == [
        "Language", "matters", "."
    ]


def test_default_engine():
    text = "Language matters."

    assert process_text(text) == process_text(text, "custom")


def test_invalid_engine():
    with pytest.raises(ValueError, match="Unsupported"):
        process_text("Language", "invalid")


def test_custom_engine_version():
    assert get_engine_version("custom") == "1.0.0"


@pytest.fixture
def spacy_available():
    return pytest.importorskip("spacy")


def test_spacy_engine(spacy_available):
    tokens = process_text("Language matters.", "spacy")

    assert [token.original_form for token in tokens] == [
        "Language", "matters", "."
    ]


def test_spacy_token_representation(spacy_available):
    tokens = process_text("Language", "spacy")

    assert isinstance(tokens[0], Token)


def test_spacy_contraction_segmentation(spacy_available):
    tokens = process_text("don't", "spacy")

    assert [token.original_form for token in tokens] == [
        "do", "n't"
    ]


def test_engine_segmentation_difference(spacy_available):
    text = "don't"

    custom = process_text(text, "custom")
    spacy = process_text(text, "spacy")

    assert len(custom) == 1
    assert len(spacy) == 2


@pytest.mark.parametrize(
    "text",
    [
        "Language matters.",
        "The researcher's theory.",
        "Café costs 3.14 euros.",
        "Cafe\u0301 and café.",
        "Multiple\nlines\tand spaces.",
        "Hello🙂world",
        "",
        "   ",
    ],
)
def test_spacy_alignment(spacy_available, text):
    tokens = process_text(text, "spacy")

    validate_tokens(text, tokens)

    for token in tokens:
        assert text[
            token.char_start:token.char_end
        ] == token.original_form


def test_spacy_normalization(spacy_available):
    tokens = process_text("LANGUAGE", "spacy")

    assert tokens[0].normalized_form == "language"


def test_spacy_version(spacy_available):
    assert get_engine_version("spacy") == spacy_available.__version__


def test_spacy_pipeline_cache(spacy_available):
    from corpusdesk.spacy_engine import get_spacy_pipeline

    assert get_spacy_pipeline() is get_spacy_pipeline()


def test_spacy_sequential_positions(spacy_available):
    tokens = process_text(
        "Human language processing.",
        "spacy",
    )

    assert [token.position for token in tokens] == [
        1, 2, 3, 4
    ]