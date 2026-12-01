"""Tests for paperbot.storage."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from paperbot.models import Paper, SummarizedPaper
from paperbot.storage import Storage


def _make_paper(arxiv_id: str, title: str = "Test Paper") -> Paper:
    return Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract="Abstract text",
        authors=["Ana Silva"],
        categories=["cs.LG"],
        published_at=datetime(2025, 1, 10, 12, 0, tzinfo=timezone.utc),
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def test_init_db_creates_parent_dir_and_papers_table(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "paperbot.db"
    storage = Storage(db_path)
    storage.init_db()
    storage.close()

    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    try:
        cols = {
            row[1]
            for row in conn.execute("PRAGMA table_info(papers)").fetchall()
        }
    finally:
        conn.close()

    assert {"arxiv_id", "title", "source", "score", "processed_at"} <= cols


def test_canonical_deduplication_across_version_variants(tmp_path: Path) -> None:
    db_path = tmp_path / "paperbot.db"
    with Storage(db_path) as storage:
        storage.init_db()
        assert storage.is_processed("2501.01234v1") is False

        paper_v1 = _make_paper("2501.01234v1", title="Versioned Paper")
        storage.mark_processed([paper_v1])

        assert storage.is_processed("2501.01234") is True
        assert storage.is_processed("2501.01234v2") is True
        assert storage.is_processed("https://arxiv.org/abs/2501.01234v3") is True
        assert storage.is_processed("https://arxiv.org/pdf/2501.01234v1.pdf") is True

        # Idempotent insert on conflict should not raise.
        paper_v2 = _make_paper("2501.01234v2", title="Versioned Paper v2")
        storage.mark_processed([paper_v2])


def test_filter_unprocessed_excludes_db_and_in_batch_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "paperbot.db"
    with Storage(db_path) as storage:
        storage.init_db()
        storage.mark_processed([_make_paper("2501.00001", "Already Sent")])

        batch = [
            _make_paper("2501.00001v2", "Already Sent v2"),
            _make_paper("2501.00002v1", "New Paper A"),
            _make_paper("2501.00002v2", "Duplicate In Batch"),
            _make_paper("2501.00003", "New Paper B"),
        ]
        unprocessed = storage.filter_unprocessed(batch)

        assert [p.title for p in unprocessed] == ["New Paper A", "New Paper B"]


def test_persistence_across_reopened_connections_and_summarized_paper(tmp_path: Path) -> None:
    db_path = tmp_path / "paperbot.db"

    storage1 = Storage(db_path)
    storage1.init_db()
    summarized = SummarizedPaper(
        paper=_make_paper("2501.77777", "Persisted Summarized Paper"),
        score=9.2,
        reason="Highly relevant to agentic workflows.",
        summary_pt="Resumo em portugues.",
    )
    storage1.mark_processed([summarized])
    storage1.close()

    storage2 = Storage(db_path)
    storage2.init_db()
    try:
        assert storage2.is_processed("2501.77777") is True
        assert storage2.is_processed("2501.99999") is False
        remaining = storage2.filter_unprocessed(
            [_make_paper("2501.77777"), _make_paper("2501.99999")]
        )
        assert [p.arxiv_id for p in remaining] == ["2501.99999"]
    finally:
        storage2.close()

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT arxiv_id, title, source, score, processed_at FROM papers WHERE arxiv_id = ?",
            ("2501.77777",),
        ).fetchone()
    finally:
        conn.close()

    assert row is not None
    assert row[0] == "2501.77777"
    assert row[1] == "Persisted Summarized Paper"
    assert row[2] == "arxiv"
    assert row[3] == 9.2
    assert isinstance(row[4], str) and len(row[4]) > 0
