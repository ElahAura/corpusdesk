# CorpusDesk

### A Computational Corpus Linguistics Workbench

**Developer:** Elah Aura  
**Project:** Harvard CS50x Final Project  
**Video demonstration:** To be added before submission  
**License:** MIT

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Flask](https://img.shields.io/badge/Flask-3.1-black)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue)
![spaCy](https://img.shields.io/badge/NLP-spaCy-09a3d5)
![Tests](https://img.shields.io/badge/Tests-311%20passed-green)

## Overview

CorpusDesk is a web-based computational corpus linguistics
workbench designed for the systematic exploration, annotation
and quantitative analysis of English-language corpora.

The application brings together natural language processing,
relational database management, symbolic grammatical retrieval,
statistical corpus analysis and research-oriented visualisation
within a unified browser-based environment.

The project was motivated by an interest in the computational
representation of linguistic structure and the development of
reproducible tools for empirical language research. Rather than
depending exclusively on existing corpus analysis software,
CorpusDesk implements its own tokenisation rules, analytical
algorithms and symbolic query language while integrating an
established NLP pipeline for automatic grammatical annotation.

## Features

| Instrument | Functionality |
|---|---|
| Corpus Management | Create, edit and delete corpora and import UTF-8 text documents |
| Concordance Explorer | Case-insensitive word and phrase retrieval with configurable KWIC context |
| Lexical Statistics | Word frequencies, vocabulary size, type-token ratio and hapax legomena |
| Linguistic Annotations | Automatic POS tagging, lemmatisation and morphological features |
| Manual Annotations | Researcher-defined token categories, labels and notes |
| Grammatical Pattern Explorer | Retrieval using symbolic grammatical queries |
| Collocation Explorer | Adjacent-word frequencies and pointwise mutual information |
| Corpus Comparison | Normalised frequency differences and vocabulary overlap |
| CSV Export | Download filtered analytical results for external analysis |

## Installation

The full application was developed and tested with Python
3.14.2 on Linux through GitHub Codespaces.

Clone the repository:

```bash
git clone https://github.com/ElahAura/corpusdesk.git
cd corpusdesk
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the complete dependency set:

```bash
python -m pip install -r requirements-model.txt
python -m pip check
```

Three dependency configurations are available:

- `requirements.txt`: Core application and testing dependencies.
- `requirements-nlp.txt`: Core dependencies and spaCy tokenisation.
- `requirements-model.txt`: Full installation including the trained
  English annotation model.

Launch the application:

```bash
python -m flask --app corpusdesk.web:create_app run
```

Open `http://127.0.0.1:5000` in a browser.

The database is initialised automatically. No external database
server or pretrained model configuration is required beyond
the selected dependency installation.

CorpusDesk is intended for local, single-user research use.

## Getting Started

1. Create a corpus from the home page.
2. Import a UTF-8 plain-text document.
3. Select the custom tokenizer or spaCy tokenizer.
4. Explore the document's tokens and processing metadata.
5. Generate automatic annotations for spaCy-tokenised documents.
6. Open the corpus analysis tools.
7. Configure an analysis and optionally export its results as CSV.

Example texts are available in the `examples/` directory.
These synthetic texts demonstrate the software's functionality
and are not representative linguistic research datasets.

## Linguistic Processing

CorpusDesk provides two tokenisation engines.

The custom rule-based tokenizer implements Unicode-aware word
segmentation, case folding, canonical Unicode normalisation,
contraction handling, hyphenated word handling and numerical
token recognition.

The spaCy engine provides an alternative English tokenisation
strategy through the spaCy NLP library.

Both engines use a common token representation containing the
original surface form, normalised form, token classification,
sequential position and original character offsets.

The application preserves original document text independently
of its tokenised representation. This makes it possible to
reconstruct contextual search results directly from the source
text.

A small diagnostic evaluation compares tokenisation behaviour
against explicitly documented reference conventions. This
evaluation is intended to expose segmentation differences,
not establish general superiority over other tokenizers.

## Automatic and Manual Annotation

Automatic linguistic annotation integrates the trained spaCy
English pipeline, en_core_web_sm.

The application stores part-of-speech tags, lemmas and available
morphological features. Before writing annotations, it validates
token alignment against the stored surface forms and character
offsets.

Model-generated annotations are stored independently of the
original tokens. Model identity, version and annotation
timestamps are recorded.

Researchers can also create their own annotation categories,
labels and notes. Manual annotations remain separate from
automatic model predictions and are preserved when automatic
annotations are regenerated.

CorpusDesk integrates an existing pretrained model; it does
not train its own grammatical tagging model.

## Symbolic Query Language

The Grammatical Pattern Explorer implements a small
domain-specific language for retrieving consecutive annotated
token sequences.

The query language supports grammatical categories, quoted
surface forms and single-token wildcards.

Examples:

| Query | Interpretation |
|---|---|
| ADJ NOUN | Adjective followed by noun |
| DET ADJ NOUN | Determiner, adjective and noun |
| NOUN VERB | Noun followed by verb |
| "the" ADJ NOUN | Literal word followed by grammatical categories |
| VERB * NOUN | Verb, one eligible token and noun |

The parser validates each query and converts its elements into
symbolic matching constraints. These constraints are translated
into parameterised relational queries over stored tokens and
annotations.

Matching is deterministic with respect to the stored
annotations. Punctuation interrupts matching sequences, and
matches cannot cross document boundaries.

## Mathematical Foundations

### Lexical statistics

Let N denote the total number of eligible word tokens and V
the number of distinct normalised word forms.

Type-token ratio:

    TTR = V / N

Relative frequency:

    P(w) = C(w) / N

Normalised frequency per million words:

    F(w) = C(w) / N × 1,000,000

The complete selected frequency distribution is calculated
before applying display limits.

### Collocation analysis

CorpusDesk extracts ordered adjacent-word pairs using
consecutive token positions.

Pointwise mutual information is calculated as:

    PMI(x, y) = log2((C(x,y) × M) / (CL(x) × CR(y)))

Here, M is the total number of eligible adjacent pairs, while
CL and CR are the left-position and right-position marginal
counts.

Joint and marginal frequencies are calculated before applying
focus-word or minimum-frequency filters.

PMI measures association relative to an independence baseline.
It is not a statistical significance test and may favour rare
word pairs.

### Comparative corpus analysis

Vocabulary overlap is measured using Jaccard similarity:

    J(A, B) = |VA ∩ VB| / |VA ∪ VB|

The application also calculates shared and exclusive word
types, normalised frequencies and absolute frequency
differences between corpora.

These measures describe observed lexical distributions rather
than semantic similarity or statistical significance.

## Software Architecture

CorpusDesk separates linguistic processing, database operations,
analytical algorithms and web presentation.

```text
CorpusDesk
├── corpusdesk/
│   ├── database.py
│   ├── schema.sql
│   ├── corpus.py
│   ├── tokenizer.py
│   ├── spacy_engine.py
│   ├── processing.py
│   ├── annotation.py
│   ├── manual.py
│   ├── concordance.py
│   ├── lexical.py
│   ├── patterns.py
│   ├── collocations.py
│   ├── comparison.py
│   ├── exports.py
│   └── web.py
├── templates/
├── static/
├── tests/
├── evaluation/
├── examples/
└── docs/
```

The Flask application handles HTTP requests, input validation,
form processing and HTML rendering. Analytical operations
are implemented in separate Python modules so that they can
also be tested independently of the browser interface.

SQLite provides persistent relational storage through seven
application tables:

- corpora
- documents
- vocabulary
- tokens
- annotations
- document_processing
- document_annotation_runs

Foreign keys, uniqueness constraints, indexes and transactions
support relational integrity and consistent data management.

Processing provenance records engine versions, processing
policy versions and Unicode versions. Compatibility checks
prevent analytical operations from silently combining
incompatible processing configurations.

## Testing and Reliability

Run the automated test suite:

```bash
python -m pytest -q
```

The complete application passed 311 automated tests in its
development environment. The published dependency configuration
was also tested through a separate repository clone and fresh
virtual environment.

The test suite covers tokenisation, Unicode handling, database
integrity, transactional imports, annotation alignment,
symbolic query parsing, statistical calculations, document
boundaries, provenance compatibility, Flask routes, CSV exports,
CSRF protection and navigation structure.

Tests requiring optional NLP dependencies may be skipped when
those dependencies are not installed.

## Limitations

CorpusDesk is designed for English-language, local, single-user
corpus exploration. It is not a distributed or production-hosted
corpus platform.

Automatic grammatical annotations depend on the accuracy of
the pretrained spaCy model. Symbolic searches operate on those
stored predictions rather than independently establishing
grammatical correctness.

Collocation analysis is restricted to adjacent ordered word
pairs. Grammatical queries support fixed-length sequences
rather than recursive syntactic structures or dependency
relations.

Type-token ratio and vocabulary overlap are sensitive to corpus
size. Statistical results are descriptive and should not be
interpreted as evidence of statistical significance.

The diagnostic tokenizer evaluation uses a small constructed
dataset and does not support general claims about linguistic
accuracy.

Large-scale performance and cross-platform compatibility have
not been comprehensively benchmarked.

## Documentation

- [Tokenisation policy](docs/tokenization_policy.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Annotation guidelines](docs/annotation_guidelines.md)

## Technologies

Python, Flask, SQLite, SQL, spaCy, Jinja, HTML, CSS,
pytest, Git, GitHub and GitHub Codespaces.

## Development and AI Assistance

CorpusDesk was developed as a CS50x final project through
an iterative, AI-assisted development workflow.

ChatGPT assisted with architectural planning, implementation
drafts, algorithm development, debugging, test design,
documentation and interface refinement. AI-assisted sections
are identified in relevant source files.

Development included executing and verifying implementations,
resolving integration problems, conducting browser tests,
checking database integrity and validating installation from
a fresh repository clone.

The project relies on established open-source libraries,
including Flask and spaCy, and integrates the pretrained
spaCy English annotation model.

## License

Released under the MIT License. See LICENSE for details.
