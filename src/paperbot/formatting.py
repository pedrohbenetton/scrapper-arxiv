"""Message formatting and provider-safe chunking for PaperBot."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date, datetime, timezone

from paperbot.models import SummarizedPaper

_URL_RE = re.compile(r"https?://\S+")


def abbreviate_authors(authors: Sequence[str]) -> str:
    """Abbreviate a list of author names for compact mobile notifications.

    Rules:
        - Empty list -> ``"Autor desconhecido"``
        - 1 author -> ``"A. Silva"``
        - 2 authors -> ``"A. Silva & B. Souza"``
        - 3+ authors -> ``"A. Silva et al."``
    """
    cleaned = [author.strip() for author in authors if author and author.strip()]
    if not cleaned:
        return "Autor desconhecido"
    if len(cleaned) == 1:
        return _abbreviate_single_author(cleaned[0])
    if len(cleaned) == 2:
        return (
            f"{_abbreviate_single_author(cleaned[0])} & "
            f"{_abbreviate_single_author(cleaned[1])}"
        )
    return f"{_abbreviate_single_author(cleaned[0])} et al."


def _abbreviate_single_author(name: str) -> str:
    parts = name.split()
    if len(parts) <= 1:
        return name
    initials = " ".join(f"{part[0].upper()}." for part in parts[:-1] if part)
    return f"{initials} {parts[-1]}" if initials else parts[-1]


def _format_score(score: float) -> str:
    numeric = float(score)
    if numeric.is_integer():
        return f"{int(numeric)}/10"
    return f"{numeric:.1f}/10"


def format_paper_block(item: SummarizedPaper, *, index: int | None = None) -> str:
    """Render a single summarized paper into a notification block."""
    prefix = f"{index}. " if index is not None else ""
    authors_str = abbreviate_authors(item.paper.authors)
    lines = [
        f"{prefix}*{item.paper.title.strip()}* ({_format_score(item.score)})",
        f"Autores: {authors_str}",
        f"Relevancia: {item.reason.strip()}",
        item.summary_pt.strip(),
        item.paper.abs_url.strip(),
        item.paper.pdf_url.strip(),
    ]
    return "\n".join(line for line in lines if line)


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split text into chunks of at most ``max_chars`` without breaking URLs.

    Prefers splitting on line boundaries, falling back to whitespace boundaries
    when a single line exceeds ``max_chars``. Non-URL tokens longer than
    ``max_chars`` are hard-split as a last resort.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    def flush_current() -> None:
        nonlocal current_lines, current_len
        if current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = []
            current_len = 0

    for raw_line in stripped.splitlines():
        line = raw_line.rstrip()
        if len(line) <= max_chars:
            added_len = len(line) if not current_lines else current_len + 1 + len(line)
            if added_len <= max_chars:
                current_lines.append(line)
                current_len = added_len
            else:
                flush_current()
                current_lines.append(line)
                current_len = len(line)
            continue

        flush_current()
        chunks.extend(_split_long_line(line, max_chars))

    flush_current()
    return [chunk for chunk in chunks if chunk]


def _split_long_line(line: str, max_chars: int) -> list[str]:
    """Split a single line exceeding ``max_chars`` on whitespace without breaking URLs."""
    tokens = line.split()
    if not tokens:
        return []

    pieces: list[str] = []
    current = ""
    for token in tokens:
        candidate = token if not current else f"{current} {token}"
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            pieces.append(current)
            current = ""

        if len(token) <= max_chars:
            current = token
        elif _URL_RE.fullmatch(token):
            # Never split inside a URL; emit as its own piece if unavoidable.
            pieces.append(token)
        else:
            for start in range(0, len(token), max_chars):
                segment = token[start : start + max_chars]
                if len(segment) == max_chars:
                    pieces.append(segment)
                else:
                    current = segment

    if current:
        pieces.append(current)
    return pieces


def format_papers(
    papers: Sequence[SummarizedPaper],
    mode: str = "digest",
    max_chars: int = 4096,
    digest_date: date | None = None,
) -> list[str]:
    """Format summarized papers into provider-sized message chunks.

    Args:
        papers: Papers to format.
        mode: ``"digest"`` (combined daily message) or ``"per_paper"``.
        max_chars: Maximum character length per message chunk.
        digest_date: Optional override for the digest header date (UTC today by default).
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if mode not in {"digest", "per_paper"}:
        raise ValueError(f"Unsupported formatting mode: {mode!r}")
    if not papers:
        return []

    if mode == "per_paper":
        messages: list[str] = []
        for item in papers:
            block = format_paper_block(item, index=None)
            messages.extend(chunk_text(block, max_chars))
        return messages

    effective_date = digest_date or datetime.now(timezone.utc).date()
    header = (
        f"PaperBot Digest - {effective_date.strftime('%d/%m/%Y')} "
        f"({len(papers)} paper{'s' if len(papers) != 1 else ''})"
    )
    blocks = [format_paper_block(item, index=idx) for idx, item in enumerate(papers, start=1)]

    messages = []
    current = header if len(header) <= max_chars else ""
    if not current:
        messages.extend(chunk_text(header, max_chars))

    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            messages.append(current)
            current = ""

        if len(block) <= max_chars:
            current = block
        else:
            messages.extend(chunk_text(block, max_chars))

    if current:
        messages.append(current)

    return messages
