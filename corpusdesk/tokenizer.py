"""Linguistic tokenization and normalization for CorpusDesk."""

# AI assistance: ChatGPT assisted with algorithm design,
# Unicode processing, implementation examples and explanations.

import unicodedata

from dataclasses import dataclass
from typing import Literal


TokenKind = Literal["word", "number", "punctuation"]


@dataclass(frozen=True, slots=True)
class Token:
    position: int
    original_form: str
    normalized_form: str
    token_kind: TokenKind
    char_start: int
    char_end: int

def normalize_form(text: str) -> str:
    """Return a normalized form without modifying the original text."""

    text = text.replace("\u2019", "'")

    text = unicodedata.normalize("NFC", text)

    return unicodedata.normalize("NFC", text.casefold())
WORD_CONNECTORS = {"'", "\u2019", "-", "\u2010", "\u2011"}


def is_letter(character: str) -> bool:
    """Return whether a character is a Unicode letter."""

    return unicodedata.category(character).startswith("L")


def is_mark(character: str) -> bool:
    """Return whether a character is a Unicode combining mark."""

    return unicodedata.category(character).startswith("M")


def is_word_character(character: str) -> bool:
    """Return whether a character can continue a word."""

    return is_letter(character) or is_mark(character)

def tokenize(text: str) -> list[Token]:
    """Segment text into aligned linguistic token objects."""

    tokens = []
    index = 0
    length = len(text)

    while index < length:

        character = text[index]

        if character.isspace():
            index += 1
            continue

        start = index

        # Word tokens
        if is_letter(character):

            index += 1

            while index < length:

                current = text[index]

                if is_word_character(current):
                    index += 1

                elif (
                    current in WORD_CONNECTORS
                    and index + 1 < length
                    and is_letter(text[index + 1])
                ):
                    index += 1

                else:
                    break

            kind = "word"

        # Number tokens
        elif character.isdecimal():

            index += 1

            while (
                index < length
                and text[index].isdecimal()
            ):
                index += 1

            # Optional decimal part
            if (
                index + 1 < length
                and text[index] == "."
                and text[index + 1].isdecimal()
            ):
                index += 1

                while (
                    index < length
                    and text[index].isdecimal()
                ):
                    index += 1

            kind = "number"

        # Punctuation and other symbols
        else:

            index += 1
            kind = "punctuation"

        original = text[start:index]

        token = Token(
            position=len(tokens) + 1,
            original_form=original,
            normalized_form=normalize_form(original),
            token_kind=kind,
            char_start=start,
            char_end=index,
        )

        tokens.append(token)

    return tokens 

def validate_tokens(text: str, tokens: list[Token]) -> None:
    """Raise ValueError if token alignment or structure is invalid."""

    previous_end = 0

    for expected_position, token in enumerate(tokens, start=1):

        if token.position != expected_position:
            raise ValueError("Invalid token position.")

        if not (
            0 <= token.char_start < token.char_end <= len(text)
        ):
            raise ValueError("Invalid character offsets.")

        if token.char_start < previous_end:
            raise ValueError("Overlapping tokens.")

        gap = text[previous_end:token.char_start]

        if any(not char.isspace() for char in gap):
            raise ValueError("Unprocessed non-whitespace characters.")

        if text[token.char_start:token.char_end] != token.original_form:
            raise ValueError("Token alignment mismatch.")

        if token.normalized_form != normalize_form(token.original_form):
            raise ValueError("Incorrect normalized form.")

        if token.token_kind not in {
            "word", "number", "punctuation"
        }:
            raise ValueError("Invalid token classification.")

        previous_end = token.char_end

    if any(not char.isspace() for char in text[previous_end:]):
        raise ValueError("Unprocessed trailing characters.")