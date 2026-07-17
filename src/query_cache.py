"""SQLite-backed cache for WikiEnv's Wikipedia queries.

Caches both successful page fetches and failures (disambiguation/page-not-
found), so repeated queries across runs/strategies never hit the network
twice and eval runs are reproducible even if the live article changes.
"""

import json
import sqlite3
from datetime import datetime, timezone


class QueryCache:
    def __init__(self, db_path: str):
        self._conn = sqlite3.connect(db_path)
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wiki_cache (
                    query      TEXT PRIMARY KEY,
                    status     TEXT NOT NULL,
                    title      TEXT,
                    content    TEXT,
                    options    TEXT,
                    fetched_at TEXT NOT NULL
                )
                """
            )

    def get(self, query: str) -> dict | None:
        """Look up a cached query. Returns None on a cache miss (nothing
        stored yet for this exact query string), or a dict describing what
        happened last time we looked it up."""
        row = self._conn.execute(
            "SELECT status, title, content, options FROM wiki_cache WHERE query = ?",
            (query,),
        ).fetchone()
        if row is None:
            return None

        status, title, content, options = row
        return {
            "status": status,
            "title": title,
            "content": content,
            "options": json.loads(options) if options else [],
        }

    def set(
        self,
        query: str,
        status: str,
        *,
        title: str | None = None,
        content: str | None = None,
        options: list[str] | None = None,
    ) -> None:
        """Store the outcome of a query (success or failure) so it never
        needs to be fetched from Wikipedia again."""
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO wiki_cache
                    (query, status, title, content, options, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    query,
                    status,
                    title,
                    content,
                    json.dumps(options or []),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def close(self) -> None:
        self._conn.close()
