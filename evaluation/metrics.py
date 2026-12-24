"""Tokenization evaluation metrics."""

# AI-assisted implementation of boundary and overlap metrics.

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Scores:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def boundary_positions(
    spans: list[tuple[int, int]],
) -> set[int]:
    """Return token boundaries within non-whitespace sequences."""

    boundaries = set()

    for previous, current in zip(spans, spans[1:]):

        if previous[1] == current[0]:
            boundaries.add(current[0])

    return boundaries


def calculate_scores(
    predicted: set,
    reference: set,
) -> Scores:
    """Calculate precision, recall and F1 from set agreement."""

    tp = len(predicted & reference)
    fp = len(predicted - reference)
    fn = len(reference - predicted)

    if not predicted and not reference:
        return Scores(0, 0, 0, 1.0, 1.0, 1.0)

    precision = tp / (tp + fp) if tp + fp else 0.0

    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return Scores(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
    )