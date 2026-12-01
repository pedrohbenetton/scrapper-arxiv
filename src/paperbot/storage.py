"""SQLite persistence for processed paper deduplication."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from paperbot.models import Paper, ScoredPaper, SummarizedPaper, normalize_arxiv_id

_CREATE_PAPERS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    score REAL,
    processed_at TEXT NOT NULL
);
"""


class Storage:
    """SQLite-backed store tracking papers already delivered to the user."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._conn: sqlite3.Connection | None = None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path)
        return self._conn

    def init_db(self) -> None:
        """Create database directories and ensure the ``papers`` table exists."""
        conn = self._ensure_conn()
        with conn:
            conn.execute(_CREATE_PAPERS_TABLE_SQL)

    def is_processed(self, arxiv_id: str) -> bool:
        """Return True if the canonical arXiv ID is already stored."""
        canonical = normalize_arxiv_id(arxiv_id)
        conn = self._ensure_conn()
        row = conn.execute(
            "SELECT 1 FROM papers WHERE arxiv_id = ? LIMIT 1",
            (canonical,),
        ).fetchone()
        return row is not None

    def filter_unprocessed(self, papers: list[Paper]) -> list[Paper]:
        """Filter out already-stored papers and in-batch duplicates, preserving order."""
        if not papers:
            return []

        conn = self._ensure_conn()
        canonical_ids = [normalize_arxiv_id(p.arxiv_id) for p in papers]
        unique_ids = list(dict.fromkeys(canonical_ids))

        existing_ids: set[str] = set()
        chunk_size = 500
        for idx in range(0, len(unique_ids), chunk_size):
            batch = unique_ids[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT arxiv_id FROM papers WHERE arxiv_id IN ({placeholders})",
                batch,
            ).fetchall()
            existing_ids.update(row[0] for row in rows)

        seen_in_batch: set[str] = set()
        result: list[Paper] = []
        for paper, canonical in zip(papers, canonical_ids, strict=True):
            if canonical in existing_ids or canonical in seen_in_batch:
                continue
            seen_in_batch.add(canonical)
            result.append(paper)
        return result

    def mark_processed(
        self,
        papers: Sequence[Paper | ScoredPaper | SummarizedPaper],
    ) -> None:
        """Persist processed papers idempotently in a single transaction."""
        if not papers:
            return

        conn = self._ensure_conn()
        processed_at = datetime.now(timezone.utc).isoformat()
        rows: list[tuple[str, str, str, float | None, str]] = []
        for item in papers:
            if isinstance(item, Paper):
                paper = item
                score: float | None = None
            else:
                paper = item.paper
                score = item.score
            rows.append(
                (
                    normalize_arxiv_id(paper.arxiv_id),
                    paper.title,
                    paper.source,
                    score,
                    processed_at,
                )
            )

        with conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO papers (arxiv_id, title, source, score, processed_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )

    def close(self) -> None:
        """Close the active SQLite connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
