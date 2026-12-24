"""Reference annotation loading and alignment validation."""

# AI-assisted implementation of reference alignment validation.

import json
from pathlib import Path


def align_reference(
    text: str,
    forms: list[str],
) -> list[tuple[int, int]]:
    """Convert manually annotated forms into character spans."""

    spans = []
    cursor = 0

    for form in forms:

        if not isinstance(form, str) or not form:
            raise ValueError("Invalid reference token.")

        if any(char.isspace() for char in form):
            raise ValueError(
                "Reference tokens cannot contain whitespace."
            )

        while cursor < len(text) and text[cursor].isspace():
            cursor += 1

        if not text.startswith(form, cursor):
            raise ValueError(
                f"Cannot align token {form!r} "
                f"at character {cursor}."
            )

        end = cursor + len(form)

        spans.append((cursor, end))

        cursor = end

    if any(not char.isspace() for char in text[cursor:]):
        raise ValueError(
            "Reference annotation does not cover the text."
        )

    return spans


def load_reference(path: str | Path) -> list[dict]:
    """Load and validate a JSONL reference dataset."""

    records = []
    seen_ids = set()

    required_fields = {
        "id",
        "category",
        "text",
        "orthographic",
        "grammatical",
    }

    with Path(path).open(encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("Expected a JSON object.")

                if not required_fields.issubset(record):
                    raise ValueError("Missing required fields.")

                for field in ("id", "category", "text"):
                    if (
                        not isinstance(record[field], str)
                        or not record[field].strip()
                    ):
                        raise ValueError(
                            f"Invalid {field}."
                        )

                if record["id"] in seen_ids:
                    raise ValueError("Duplicate reference ID.")

                for convention in (
                    "orthographic",
                    "grammatical",
                ):
                    forms = record[convention]

                    if not isinstance(forms, list):
                        raise ValueError(
                            f"Invalid {convention} annotation."
                        )

                    align_reference(record["text"], forms)

                seen_ids.add(record["id"])
                records.append(record)

            except ValueError as exc:
                raise ValueError(
                    f"Reference error on line {line_number}: {exc}"
                ) from exc

    if not records:
        raise ValueError("Reference dataset is empty.")

    return records


if __name__ == "__main__":

    import sys

    path = sys.argv[1]

    records = load_reference(path)

    print(f"Validated {len(records)} reference records.")