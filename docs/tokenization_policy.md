# CorpusDesk Tokenization Policy

## 1. Scope

CorpusDesk initially targets English-language written corpora.
Its custom tokenizer is a deterministic, Unicode-aware,
rule-based tokenizer designed for corpus exploration.

## 2. Token categories

- Word: sequences of Unicode letters and combining marks,
  including permitted internal apostrophes and hyphens.
- Number: sequences of decimal digits, optionally containing
  a decimal separator.
- Punctuation: remaining non-whitespace characters,
  including punctuation and symbols.

## 3. Segmentation rules

- Whitespace separates tokens and is not stored as a token.
- Internal apostrophes are preserved in words.
- Internal hyphens are preserved in words.
- Decimal numbers are preserved as single tokens.
- Em dashes and en dashes are separate tokens.
- Punctuation is preserved rather than discarded.

## 4. Normalization

Normalized forms use Unicode NFC normalization and
case folding.

Curly apostrophes are mapped to straight apostrophes.
Original surface forms remain unchanged.

Normalization does not include stemming or lemmatization.

## 5. Character alignment

Token positions are one-based.
Character offsets are zero-based and end-exclusive.

Every token must satisfy:

    text[char_start:char_end] == original_form

Offsets refer to the original, unmodified Python string.

## 6. Lexical statistics

Word tokens are included in lexical statistics by default.
Numbers and punctuation are retained but excluded from
default lexical calculations.

## 7. Limitations

The tokenizer does not perform morphological segmentation,
syntactic parsing, named entity recognition, or
language-specific disambiguation.

Abbreviations, URLs, scientific notation, thousands
separators and complex multilingual text may require
additional processing rules.

## 8. Comparative evaluation

The custom tokenizer will be evaluated against spaCy
and a manually annotated reference dataset.

Evaluation will examine segmentation accuracy,
linguistic disagreements, computational efficiency,
and downstream effects on corpus statistics.
## 9. Alternative spaCy Engine

CorpusDesk optionally supports the English spaCy tokenizer.

Both engines produce a unified token representation and
share the same normalization and structural validation
functions.

The spaCy engine may segment contractions, possessives,
hyphenated expressions and other linguistic constructions
differently from the custom engine.

Token classification is mapped to CorpusDesk's simplified
word, number and punctuation categories. Classification
of mixed alphanumeric expressions may differ between
engines.

The initial spaCy integration uses a blank English
pipeline without trained linguistic annotation components.

Engine names and versions must be recorded when processed
documents are stored.