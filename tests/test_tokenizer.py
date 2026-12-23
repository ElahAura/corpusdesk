"""Tests for CorpusDesk linguistic processing."""

# AI assistance: ChatGPT assisted with test design,
# linguistic edge cases and pytest implementation examples.

from dataclasses import replace

import pytest

from corpusdesk.tokenizer import (
    Token,
    tokenize,
    normalize_form,
    validate_tokens,
)


def forms(text):
    """Return original token forms for segmentation tests."""

    return [token.original_form for token in tokenize(text)]

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Language matters.", ["Language", "matters", "."]),
        ("don't", ["don't"]),
        ("researcher's", ["researcher's"]),
        ("researcher’s", ["researcher’s"]),
        ("well-known", ["well-known"]),
        ("state-of-the-art", ["state-of-the-art"]),
        ("word—word", ["word", "—", "word"]),
        ("word–word", ["word", "–", "word"]),
        ("word--word", ["word", "-", "-", "word"]),
        ("'language'", ["'", "language", "'"]),
        ("“Language”", ["“", "Language", "”"]),
        ("Hello!!!", ["Hello", "!", "!", "!"]),
        ("2026", ["2026"]),
        ("3.14", ["3.14"]),
        ("3.14.", ["3.14", "."]),
        ("1,000", ["1", ",", "000"]),
        ("COVID-19", ["COVID", "-", "19"]),
        ("café", ["café"]),
        ("naïve", ["naïve"]),
        ("cafe\u0301", ["cafe\u0301"]),
        ("Straße", ["Straße"]),
        ("Hello\nworld", ["Hello", "world"]),
        ("Hello\tworld", ["Hello", "world"]),
        ("Hello\u00a0world", ["Hello", "world"]),
        ("", []),
        ("   \n\t", []),
        ("...", [".", ".", "."]),
        ("word\u2011word", ["word\u2011word"]),
        ("word\u2010word", ["word\u2010word"]),
        ("Hello🙂", ["Hello", "🙂"]),
    ],
)
def test_segmentation(text, expected):
    assert forms(text) == expected
@pytest.mark.parametrize(
    "original, expected",
    [
        ("LANGUAGE", "language"),
        ("Language", "language"),
        ("Café", "café"),
        ("Cafe\u0301", "café"),
        ("Straße", "strasse"),
        ("DON'T", "don't"),
        ("Don’t", "don't"),
        ("3.14", "3.14"),
        (".", "."),
        ("", ""),
    ],
)
def test_normalization(original, expected):
    assert normalize_form(original) == expected


def test_normalization_preserves_original():
    text = "Cafe\u0301"

    token = tokenize(text)[0]

    assert token.original_form == text
    assert token.normalized_form == "café"

    assert len(token.original_form) == 5
    assert len(token.normalized_form) == 4


@pytest.mark.parametrize(
    "text",
    ["Language", "Straße", "Cafe\u0301", "Don’t"],
)
def test_normalization_idempotence(text):
    normalized = normalize_form(text)

    assert normalize_form(normalized) == normalized
@pytest.mark.parametrize(
    "text, expected_kind",
    [
        ("language", "word"),
        ("don't", "word"),
        ("well-known", "word"),
        ("café", "word"),
        ("2026", "number"),
        ("3.14", "number"),
        ("١٢٣", "number"),
        (".", "punctuation"),
        ("!", "punctuation"),
        ("—", "punctuation"),
        ("$", "punctuation"),
        ("🙂", "punctuation"),
    ],
)
def test_token_classification(text, expected_kind):
    tokens = tokenize(text)

    assert len(tokens) == 1
    assert tokens[0].token_kind == expected_kind
@pytest.mark.parametrize(
    "text",
    [
        "Language matters.",
        "  Leading and trailing spaces.  ",
        "Multiple\nlines\tand spaces.",
        "Cafe\u0301 and café.",
        "The researcher’s well-known theory.",
        "3.14 euros.",
        "Hello🙂world",
        "",
        "   ",
    ],
)
def test_character_alignment(text):
    tokens = tokenize(text)

    for token in tokens:
        extracted = text[token.char_start:token.char_end]

        assert extracted == token.original_form

    validate_tokens(text, tokens)


def test_exact_offsets():
    tokens = tokenize("Don't stop.")

    actual = [
        (token.char_start, token.char_end)
        for token in tokens
    ]

    assert actual == [(0, 5), (6, 10), (10, 11)]


def test_sequential_positions():
    tokens = tokenize("Human language processing.")

    assert [token.position for token in tokens] == [
        1, 2, 3, 4
    ]


def test_no_overlapping_tokens():
    tokens = tokenize("Language, cognition, and meaning.")

    for previous, current in zip(tokens, tokens[1:]):
        assert previous.char_end <= current.char_start


def test_complete_non_whitespace_coverage():
    text = "Language matters.\nCognition matters too."

    tokens = tokenize(text)

    reconstructed = "".join(
        token.original_form for token in tokens
    )

    expected = "".join(
        char for char in text if not char.isspace()
    )

    assert reconstructed == expected


def test_deterministic_tokenization():
    text = "The researcher’s theory."

    assert tokenize(text) == tokenize(text)
def test_validator_rejects_invalid_position():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[0] = replace(tokens[0], position=99)

    with pytest.raises(ValueError, match="position"):
        validate_tokens(text, tokens)


def test_validator_rejects_invalid_offsets():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[0] = replace(tokens[0], char_start=-1)

    with pytest.raises(ValueError, match="offsets"):
        validate_tokens(text, tokens)


def test_validator_rejects_overlapping_tokens():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[1] = replace(tokens[1], char_start=3)

    with pytest.raises(ValueError, match="Overlapping"):
        validate_tokens(text, tokens)


def test_validator_rejects_alignment_mismatch():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[0] = replace(tokens[0], original_form="Wrong")

    with pytest.raises(ValueError, match="alignment"):
        validate_tokens(text, tokens)


def test_validator_rejects_incorrect_normalization():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[0] = replace(
        tokens[0],
        normalized_form="incorrect",
    )

    with pytest.raises(ValueError, match="normalized"):
        validate_tokens(text, tokens)


def test_validator_rejects_invalid_classification():
    text = "Language matters."
    tokens = tokenize(text)

    tokens[0] = replace(tokens[0], token_kind="invalid")

    with pytest.raises(ValueError, match="classification"):
        validate_tokens(text, tokens)


def test_validator_rejects_missing_initial_content():
    text = "Language matters."
    tokens = tokenize(text)[1:]

    tokens = [
        replace(token, position=index)
        for index, token in enumerate(tokens, start=1)
    ]

    with pytest.raises(ValueError, match="Unprocessed"):
        validate_tokens(text, tokens)


def test_validator_rejects_missing_trailing_content():
    text = "Language matters."
    tokens = tokenize(text)[:-1]

    with pytest.raises(ValueError, match="trailing"):
        validate_tokens(text, tokens)


def test_validator_rejects_empty_tokens_for_nonempty_text():
    with pytest.raises(ValueError, match="trailing"):
        validate_tokens("Language", [])
def test_token_data_structure():
    token = tokenize("Language")[0]

    assert isinstance(token, Token)

    assert token.position == 1
    assert token.original_form == "Language"
    assert token.normalized_form == "language"
    assert token.token_kind == "word"
    assert token.char_start == 0
    assert token.char_end == 8


def test_token_immutability():
    token = tokenize("Language")[0]

    with pytest.raises(AttributeError):
        token.position = 2