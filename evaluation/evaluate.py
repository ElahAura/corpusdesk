"""Compare CorpusDesk tokenization engines."""

# AI-assisted implementation of aggregate evaluation.

import argparse
import json

from dataclasses import asdict
from pathlib import Path

from corpusdesk.processing import (
    process_text,
    get_engine_version,
)

from evaluation.reference import (
    load_reference,
    align_reference,
)

from evaluation.metrics import (
    boundary_positions,
    calculate_scores,
)


def evaluate_engine(records, engine):
    """Evaluate one engine under both reference conventions."""

    if not records:
        raise ValueError("Evaluation dataset is empty.")

    processed = {
        record["id"]: process_text(record["text"], engine)
        for record in records
    }

    results = {
        "engine": engine,
        "version": get_engine_version(engine),
        "sentences": len(records),
        "conventions": {},
    }

    for convention in ("orthographic", "grammatical"):

        predicted_boundaries = set()
        reference_boundaries = set()

        predicted_spans = set()
        reference_spans = set()

        exact_matches = 0
        predicted_count = 0
        reference_count = 0

        disagreements = []

        for record in records:

            record_id = record["id"]

            tokens = processed[record_id]

            predicted = [
                (token.char_start, token.char_end)
                for token in tokens
            ]

            reference = align_reference(
                record["text"],
                record[convention],
            )

            predicted_count += len(predicted)
            reference_count += len(reference)

            predicted_boundaries.update(
                (record_id, position)
                for position in boundary_positions(predicted)
            )

            reference_boundaries.update(
                (record_id, position)
                for position in boundary_positions(reference)
            )

            predicted_spans.update(
                (record_id, start, end)
                for start, end in predicted
            )

            reference_spans.update(
                (record_id, start, end)
                for start, end in reference
            )

            if predicted == reference:
                exact_matches += 1

            else:
                disagreements.append({
                    "id": record_id,
                    "category": record["category"],
                    "text": record["text"],
                    "predicted": [
                        token.original_form
                        for token in tokens
                    ],
                    "reference": record[convention],
                })

        results["conventions"][convention] = {

            "boundary_scores": asdict(
                calculate_scores(
                    predicted_boundaries,
                    reference_boundaries,
                )
            ),

            "span_scores": asdict(
                calculate_scores(
                    predicted_spans,
                    reference_spans,
                )
            ),

            "exact_sentence_matches": exact_matches,

            "exact_sentence_agreement": (
                exact_matches / len(records)
            ),

            "predicted_token_count": predicted_count,

            "reference_token_count": reference_count,

            "disagreements": disagreements,
        }

    return results


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate CorpusDesk tokenization engines."
    )

    parser.add_argument(
        "--dataset",
        default="evaluation/data/pilot.jsonl",
    )

    parser.add_argument(
        "--output",
        default="evaluation/results/tokenization_comparison.json",
    )

    args = parser.parse_args()

    records = load_reference(args.dataset)

    report = {
        "dataset": args.dataset,
        "sentence_count": len(records),
        "engines": [
            evaluate_engine(records, engine)
            for engine in ("custom", "spacy")
        ],
    }

    output = Path(args.output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    for result in report["engines"]:

        print(
            f"\n{result['engine']} "
            f"({result['version']})"
        )

        for convention, scores in result["conventions"].items():

            print(f"\n  {convention.upper()}")

            print(
                "  Boundary F1:",
                f"{scores['boundary_scores']['f1']:.4f}",
            )

            print(
                "  Token-span F1:",
                f"{scores['span_scores']['f1']:.4f}",
            )

            print(
                "  Exact sentence agreement:",
                f"{scores['exact_sentence_agreement']:.2%}",
            )

            print(
                "  Predicted tokens:",
                scores["predicted_token_count"],
            )

            print(
                "  Reference tokens:",
                scores["reference_token_count"],
            )

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":
    main()