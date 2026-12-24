"""Unified linguistic processing interface for CorpusDesk."""

# AI assistance: ChatGPT assisted with processing abstraction
# and engine-selection architecture.

from typing import Literal

from corpusdesk.tokenizer import (
    Token,
    tokenize,
    validate_tokens,
)

from corpusdesk.spacy_engine import tokenize_spacy


Engine = Literal["custom", "spacy"]

CUSTOM_TOKENIZER_VERSION = "1.0.0"


def process_text(
    text: str,
    engine: Engine = "custom",
) -> list[Token]:
    """Process text using the selected tokenization engine."""

    if engine == "custom":
        tokens = tokenize(text)

    elif engine == "spacy":
        tokens = tokenize_spacy(text)

    else:
        raise ValueError(
            f"Unsupported processing engine: {engine}"
        )

    validate_tokens(text, tokens)

    return tokens


def get_engine_version(engine: Engine) -> str:
    """Return the version of the selected processing engine."""

    if engine == "custom":
        return CUSTOM_TOKENIZER_VERSION

    if engine == "spacy":
        from corpusdesk.spacy_engine import get_spacy_version

        return get_spacy_version()

    raise ValueError(
        f"Unsupported processing engine: {engine}"
    )