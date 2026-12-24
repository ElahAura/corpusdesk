# Tokenization Engine Evaluation

## Purpose

This technical evaluation documents segmentation
differences between the two tokenization engines
available in CorpusDesk.

## Processing Engines

- CorpusDesk rule-based tokenizer
- spaCy English tokenizer

Both engines share the same token representation,
normalization function and character alignment requirements.

## Evaluation Dataset

The diagnostic dataset contains ten constructed English
sentences covering ten linguistic categories.

Each sentence has orthographic and grammatical
reference annotations.

The sentences and annotations were generated with AI
assistance according to project-defined guidelines.

## Metrics

- Internal token boundary precision, recall and F1
- Exact token-span precision, recall and F1
- Exact sentence agreement
- Token counts

Precision, recall and F1 are calculated using
micro-aggregation across the diagnostic dataset.

Two empty sets are treated as perfect agreement.

Whitespace-separated boundaries are excluded from
the internal boundary evaluation.

## Reproducibility

Run:

    python -m evaluation.evaluate

The resulting JSON report records engine versions,
evaluation metrics and individual segmentation
disagreements.

## Limitations

The small constructed dataset is intended for technical
verification rather than generalizable accuracy assessment.

Reference annotations are not independently validated.

Neither reference convention represents a universally
correct definition of tokenization.