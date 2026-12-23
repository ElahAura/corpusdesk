"""Database connection and initialisation utilities for CorpusDesk."""

# AI assistance: ChatGPT assisted with database connection design,
# initialisation logic and explanations of SQLite behaviour.

import sqlite3
from pathlib import Path
from contextlib import closing


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DB_PATH = PROJECT_ROOT / "instance" / "corpusdesk.db"

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_connection(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> sqlite3.Connection:
    """Open a database connection with foreign-key enforcement."""

    connection = sqlite3.connect(db_path)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def init_db(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Initialise the database using the SQL schema."""

    db_path = Path(db_path)

    db_path.parent.mkdir(parents=True, exist_ok=True)

    schema = SCHEMA_PATH.read_text(encoding="utf-8")

    with closing(get_connection(db_path)) as connection:
        connection.executescript(schema)
        connection.commit()


if __name__ == "__main__":
    init_db()
    print(f"Database initialised: {DEFAULT_DB_PATH}")