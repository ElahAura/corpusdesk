"""Optional spaCy tokenization engine for CorpusDesk."""


from functools import lru_cache

from corpusdesk.tokenizer import (
    Token,
    TokenKind,
    normalize_form,
    is_letter,
    validate_tokens,
)


@lru_cache(maxsize=1)
def get_spacy_pipeline():
    """Load and cache the optional English spaCy tokenizer."""

    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is not installed. Install optional NLP "
            "dependencies using requirements-nlp.txt."
        ) from exc

    return spacy.blank("en")


def get_spacy_version() -> str:
    """Return the installed spaCy version."""

    from importlib.metadata import version

    return version("spacy")


def classify_spacy_token(text: str) -> TokenKind:
    """Map spaCy token forms to CorpusDesk token categories."""

    parts = text.split(".")

    if (
        len(parts) <= 2
        and all(part.isdecimal() for part in parts)
    ):
        return "number"

    if any(is_letter(character) for character in text):
        return "word"

    return "punctuation"


def tokenize_spacy(text: str) -> list[Token]:
    """Convert spaCy tokens into CorpusDesk token objects."""

    nlp = get_spacy_pipeline()

    document = nlp.make_doc(text)

    tokens = []

    for spacy_token in document:

        if spacy_token.is_space:
            continue

        original = spacy_token.text

        start = spacy_token.idx
        end = start + len(original)

        token = Token(
            position=len(tokens) + 1,
            original_form=original,
            normalized_form=normalize_form(original),
            token_kind=classify_spacy_token(original),
            char_start=start,
            char_end=end,
        )

        tokens.append(token)

    validate_tokens(text, tokens)

    return tokens
