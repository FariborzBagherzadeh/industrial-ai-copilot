import os
from contextlib import contextmanager

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row


def get_database_url() -> str:
    """Load the database connection URL."""

    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    return database_url


@contextmanager
def get_connection():
    """Open and safely close a database connection."""

    with psycopg.connect(
        get_database_url(),
        row_factory=dict_row,
    ) as connection:
        register_vector(connection)

        yield connection
