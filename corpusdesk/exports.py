"""CSV serialization for corpus analysis results."""

# AI-assisted CSV serialization and spreadsheet safety.

import csv
from io import StringIO

from flask import Response


def spreadsheet_safe(value):
    """Prevent text from being interpreted as a spreadsheet formula."""

    if isinstance(value, str):

        if (
            value.startswith(("\t", "\r", "\n"))
            or value.lstrip().startswith(("=", "+", "-", "@"))
        ):
            return "'" + value

    return value


def csv_download(rows, fields, filename):
    """Return analytical results as a downloadable CSV file."""

    buffer = StringIO(newline="")

    writer = csv.writer(buffer)

    writer.writerow(fields)

    for row in rows:

        writer.writerow([
            spreadsheet_safe(row[field])
            for field in fields
        ])

    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                f'attachment; filename="{filename}"'
        },
    )
