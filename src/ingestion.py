from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List


_ARTICLE_ID_RE = re.compile(r"^Article:\s*(\S+)", re.IGNORECASE)
_UPDATED_RE = re.compile(r"^Last updated:\s*(.+)$", re.IGNORECASE)


def parse_article(file_path: Path) -> Dict[str, str]:
    """Parse a Markdown help centre article into metadata and body content."""
    text = file_path.read_text(encoding="utf-8").strip()
    lines = text.splitlines()

    title = ""
    article_id = file_path.stem
    last_updated = ""
    body_lines: List[str] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if i == 0 and stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            continue

        id_match = _ARTICLE_ID_RE.match(stripped)
        if id_match and not body_lines:
            article_id = id_match.group(1).strip()
            continue

        upd_match = _UPDATED_RE.match(stripped)
        if upd_match and not body_lines:
            last_updated = upd_match.group(1).strip()
            continue

        if not body_lines and not stripped:
            continue

        body_lines.append(line)

    content = "\n".join(body_lines).strip()
    return {
        "article_id": article_id,
        "title": title,
        "last_updated": last_updated,
        "content": content,
        "source_file": file_path.name,
    }


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            current = para

        while len(current) > chunk_size:
            split_at = current.rfind(" ", 0, chunk_size)
            if split_at <= 0:
                split_at = chunk_size
            chunks.append(current[:split_at].strip())
            start = max(0, split_at - overlap)
            current = current[start:].strip()

    if current:
        chunks.append(current)

    return chunks


def load_and_chunk_articles(
    articles_dir: str | Path = "data/articles",
    chunk_size: int = 600,
    overlap: int = 100,
) -> List[Dict[str, str | int]]:
    """Load all Markdown articles from articles_dir and return metadata-rich chunks."""
    articles_path = Path(articles_dir)
    if not articles_path.exists():
        raise FileNotFoundError(f"Articles directory not found: {articles_path}")

    md_files = sorted(articles_path.glob("*.md"))
    if not md_files:
        raise ValueError(f"No Markdown files found in: {articles_path}")

    all_chunks: List[Dict[str, str | int]] = []
    for md_file in md_files:
        article = parse_article(md_file)
        header = (
            f"Article {article['article_id']} | "
            f"Title: {article['title']} | "
            f"Last updated: {article['last_updated']}"
        )
        pieces = chunk_text(article["content"], chunk_size=chunk_size, overlap=overlap)
        if not pieces:
            pieces = [article["title"]]

        for idx, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "article_id": article["article_id"],
                    "title": article["title"],
                    "last_updated": article["last_updated"],
                    "source_file": article["source_file"],
                    "chunk_index": idx,
                    "text": f"{header}\n{piece}",
                    "body": piece,
                }
            )

    return all_chunks
